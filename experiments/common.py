"""Shared machinery for the trivariate (n = 3) ASE experiments.

For every replication one sample of size N is drawn from a 3D copula and four
estimators are built from it:

    ELBC  empirical linear B-spline copula      (SplineFunction degree 1, k = N)
    EQQ   empirical quasi-interpolating spline  (SplineFunction degree 2, k = N)
    EC    empirical copula
    EBC   empirical beta copula

Each is scored against the true copula by the average squared error (ASE) on the
equally spaced grid used in Shen, Zhu and Song and in the manuscript: (3N+1)^3
points of [0,1]^3 with the boundary removed, i.e. (3N-1)^3 points.

Because that grid is a tensor product, every estimator is evaluated one axis at
a time (matrix products) instead of point by point. check_fast_evaluators.py
verifies this against the library's own pointwise code (approx_error).
"""

import argparse
import csv
import datetime as dt
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.special import betainc

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from copula import ClaytonCopula, FrankCopula, GaussianCopula, GumbelCopula  # noqa: E402
from copula.spearman import parameter_for_spearman  # noqa: E402
from splines import SplineFunction, VertexGrid  # noqa: E402
from splines.vertex_grid import _sample_ranks  # noqa: E402

# name -> (class, integer id used in the seeds; never change these ids)
FAMILIES = {
    "clayton": (ClaytonCopula, 1),
    "gumbel": (GumbelCopula, 2),
    "gaussian": (GaussianCopula, 3),
    "frank": (FrankCopula, 4),
}
ESTIMATORS = ("ELBC", "EQQ", "EC", "EBC")
DEFAULT_RHO = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_SEED = 20261221
RESULTS_DIR = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------- grid and truth
def axis_points(N):
    """One axis of the paper grid: linspace(0, 1, 3N+1) without its two endpoints."""
    return np.linspace(0.0, 1.0, 3 * N + 1)[1:-1]


def slab_rows(m, target=2_000_000):
    """Rows of the first axis processed at once, keeping a slab near `target` values."""
    return max(1, target // (m * m))


def truth_grid(copula, g):
    """True copula on the tensor grid g x g x g, as an (m, m, m) array."""
    m = len(g)
    out = np.empty((m, m, m))
    step = slab_rows(m, 1_000_000)
    for a0 in range(0, m, step):
        a1 = min(a0 + step, m)
        out[a0:a1] = copula(g[a0:a1, None, None], g[None, :, None], g[None, None, :])
    return out


# --------------------------------------------------------------- fast evaluators
def basis_matrix(g, k, degree):
    """(len(g), degree*k+1) matrix of Bernstein weights, matching SplineFunction."""
    cell = np.minimum((g * k).astype(int), k - 1)
    t = g * k - cell
    weights = [1 - t, t] if degree == 1 else [(1 - t) ** 2, 2 * t * (1 - t), t**2]
    matrix = np.zeros((len(g), degree * k + 1))
    rows = np.arange(len(g))
    for offset, w in enumerate(weights):
        matrix[rows, degree * cell + offset] = w
    return matrix


def spline_slab(coefficients, B, a0, a1):
    """Spline values on rows a0:a1 of the grid, shape (a1-a0, m, m)."""
    t = np.tensordot(B[a0:a1], coefficients, axes=(1, 0))
    t = np.tensordot(t, B, axes=(1, 1))
    return np.tensordot(t, B, axes=(1, 1))


def product_slab(factors, a0, a1, N):
    """(1/N) sum_i F1[a,i] F2[b,i] F3[c,i] for rows a0:a1, shape (a1-a0, m, m)."""
    f1, f2, f3 = factors
    m = f2.shape[0]
    p = (f1[a0:a1, None, :] * f2[None, :, :]).reshape(-1, N)
    return (p @ f3.T).reshape(a1 - a0, m, m) / N


def empirical_factors(ranks, g, N):
    """Per-axis indicator matrices of the empirical copula."""
    return [((ranks[:, j] / N)[None, :] <= g[:, None]).astype(float) for j in range(3)]


def beta_factors(ranks, g, N):
    """Per-axis Beta(R, N-R+1) distribution functions of the empirical beta copula."""
    out = []
    for j in range(3):
        r = ranks[:, j].astype(float)[None, :]
        out.append(betainc(r, (N - ranks[:, j] + 1).astype(float)[None, :], g[:, None]))
    return out


def ase_all(observations, truth, g):
    """ASE of ELBC, EQQ, EC and EBC for one sample, on the grid g x g x g."""
    N = len(observations)
    m = len(g)
    ranks = _sample_ranks(observations)
    vertex_grid = VertexGrid.from_sample(observations)  # k = N
    spline1 = SplineFunction(vertex_grid, degree=1).coefficients
    spline2 = SplineFunction(vertex_grid, degree=2).coefficients
    B1, B2 = basis_matrix(g, N, 1), basis_matrix(g, N, 2)
    ec, ebc = empirical_factors(ranks, g, N), beta_factors(ranks, g, N)
    sums = dict.fromkeys(ESTIMATORS, 0.0)
    step = slab_rows(m)
    for a0 in range(0, m, step):
        a1 = min(a0 + step, m)
        t = truth[a0:a1]
        slabs = {
            "ELBC": spline_slab(spline1, B1, a0, a1),
            "EQQ": spline_slab(spline2, B2, a0, a1),
            "EC": product_slab(ec, a0, a1, N),
            "EBC": product_slab(ebc, a0, a1, N),
        }
        for name, s in slabs.items():
            sums[name] += float(np.sum((s - t) ** 2))
    return {name: total / m**3 for name, total in sums.items()}


# --------------------------------------------------------------------- utilities
def make_copula(family, rho):
    """3D copula whose pairwise Spearman correlation is rho; returns (copula, parameter)."""
    cls = FAMILIES[family][0]
    theta = parameter_for_spearman(cls, rho)
    return cls(theta, dimension=3), theta


def replication_rng(seed, family, N, rho, rep):
    """Random generator keyed to the task, not to the process that runs it."""
    key = [seed, FAMILIES[family][1], N, int(round(rho * 1000)), rep]
    return np.random.default_rng(np.random.SeedSequence(key))


COLUMNS = ["family", "N", "rho", "theta", "rep"] + [f"ase_{e}" for e in ESTIMATORS]


def stamp():
    return f"[{dt.datetime.now():%H:%M:%S}]"


def read_rows(csv_path, family, N):
    """Read a results file, refusing a file that is not this family and N."""
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{csv_path} does not have the expected columns")
        rows = list(reader)
    bad = [r for r in rows if r["family"] != family or int(r["N"]) != N]
    if bad:
        raise ValueError(f"{csv_path} contains {len(bad)} rows that are not {family} with N={N}")
    return rows


def mean_se(values):
    v = np.asarray(values, dtype=float)
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return v.mean(), se


def write_summary(csv_path, family, N):
    """Rebuild <stem>_summary.csv from the raw rows: one row per rho, ASE x 1e-4."""
    rows = read_rows(csv_path, family, N)
    header = ["rho", "theta", "reps"]
    for e in ESTIMATORS:
        header += [f"{e}_x1e4", f"{e}_se_x1e4"]
    out = []
    for rho in sorted({float(r["rho"]) for r in rows}):
        sel = [r for r in rows if float(r["rho"]) == rho]
        line = [rho, sel[0]["theta"], len(sel)]
        for e in ESTIMATORS:
            m, s = mean_se([float(r[f"ase_{e}"]) * 1e4 for r in sel])
            line += [f"{m:.4f}", f"{s:.4f}"]
        out.append(line)
    path = csv_path.with_name(csv_path.stem + "_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(out)
    return path, out


# -------------------------------------------------------------------------- main
def main(family, argv=None):
    parser = argparse.ArgumentParser(description=f"3D ASE experiment for the {family} copula")
    parser.add_argument("--N", type=int, default=100, help="sample size; spline grid k = N")
    parser.add_argument("--reps", type=int, default=100, help="replications per rho")
    parser.add_argument("--rho", type=float, nargs="+", default=list(DEFAULT_RHO),
                        help="pairwise Spearman correlations")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="master seed")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--resume", type=Path, default=None,
                        help="existing results .csv of this family and N to continue")
    args = parser.parse_args(argv)

    done = set()
    if args.resume:
        csv_path = args.resume
        try:
            done = {(float(r["rho"]), int(r["rep"])) for r in read_rows(csv_path, family, args.N)}
        except (OSError, ValueError) as e:
            print(f"ERROR: cannot resume: {e}", file=sys.stderr)
            return 2
    else:
        args.outdir.mkdir(parents=True, exist_ok=True)
        csv_path = args.outdir / f"N{args.N}_{family.capitalize()}_{dt.datetime.now():%Y%m%d_%H%M%S}.csv"
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)

    t0 = time.perf_counter()
    print(f"{stamp()} {family} N={args.N} reps={args.reps} rho={args.rho} seed={args.seed}", flush=True)
    print(f"{stamp()} writing {csv_path}"
          + (f" (resuming, {len(done)} rows already there)" if args.resume else ""), flush=True)

    status = "OK"
    try:
        g = axis_points(args.N)
        for rho in args.rho:
            copula, theta = make_copula(family, rho)
            if all((rho, rep) in done for rep in range(args.reps)):
                continue
            t = time.perf_counter()
            truth = truth_grid(copula, g)
            print(f"{stamp()} rho={rho}: theta={theta:.6f}, true copula computed in "
                  f"{time.perf_counter() - t:.0f}s", flush=True)
            for rep in range(args.reps):
                if (rho, rep) in done:
                    continue
                t = time.perf_counter()
                rng = replication_rng(args.seed, family, args.N, rho, rep)
                sample = copula.sample(args.N, rng)
                ase = ase_all(sample, truth, g)
                with open(csv_path, "a", newline="") as f:
                    csv.writer(f).writerow([family, args.N, rho, f"{theta:.10g}", rep]
                                           + [f"{ase[e]:.10e}" for e in ESTIMATORS])
                if rep == 0 or (rep + 1) % 20 == 0:
                    print(f"{stamp()}   rho={rho} rep {rep + 1}/{args.reps} "
                          f"({time.perf_counter() - t:.1f}s)", flush=True)
            del truth
    except BaseException:
        status = "FAILED"
        print(f"{stamp()} ERROR:\n" + traceback.format_exc(), file=sys.stderr, flush=True)
    finally:
        try:
            path, table = write_summary(csv_path, family, args.N)
            print(f"{stamp()} summary written to {path}", flush=True)
        except Exception as e:
            status = "FAILED"
            print(f"{stamp()} could not write summary: {e}", file=sys.stderr, flush=True)
        print(f"{stamp()} {status}  {family}  N={args.N}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    return 0 if status == "OK" else 1
