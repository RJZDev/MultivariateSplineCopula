"""Check the per-axis evaluators against the library's pointwise code.

For a small N and every family, the ASE of ELBC, EQQ, EC and EBC from common.ase_all
must equal approx_error(...) on the same grid. Run: python check_fast_evaluators.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from copula import EmpiricalBetaCopula, EmpiricalCopula  # noqa: E402
from splines import SplineFunction, VertexGrid  # noqa: E402
from splines.approximation_error import approx_error  # noqa: E402

N = 12
worst = 0.0
for family in common.FAMILIES:
    copula, theta = common.make_copula(family, 0.5)
    sample = copula.sample(N, np.random.default_rng(1))
    g = common.axis_points(N)
    fast = common.ase_all(sample, common.truth_grid(copula, g), g)
    grid = VertexGrid.from_sample(sample)
    reference = {
        "ELBC": SplineFunction(grid, degree=1),
        "EQQ": SplineFunction(grid, degree=2),
        "EC": EmpiricalCopula(sample),
        "EBC": EmpiricalBetaCopula(sample),
    }
    for name, estimator in reference.items():
        slow = approx_error(estimator, copula, resolution=3 * N + 1, interior=True)["ase"]
        rel = abs(fast[name] - slow) / slow
        worst = max(worst, rel)
        print(f"{family:<9}{name:<5} fast {fast[name]:.6e}  pointwise {slow:.6e}  rel diff {rel:.1e}")
print("worst relative difference:", f"{worst:.1e}")
sys.exit(0 if worst < 1e-9 else 1)
