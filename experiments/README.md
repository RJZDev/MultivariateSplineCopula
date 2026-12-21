# 3D ASE experiments

Scores ELBC, EQQ (splines with k = N), the empirical copula (EC) and the empirical beta copula (EBC)
against the true trivariate copula. ASE is averaged over the (3N+1)^3 grid with the boundary removed,
as in the manuscript. `rho` is the pairwise Spearman correlation (same value for every pair).

Run from `experiments/testrunners`:

    python run_n30.py       # all four copulas, N=30, 100 reps, rho 0.0..0.9
    python run_n50.py
    python run_n100.py
    python run_clayton.py --N 100 --reps 100     # one copula, custom settings
    python run_experiment.py --N 100 --only clayton gaussian
    python check_fast_evaluators.py              # quick sanity check

Output, in `results/`, two files per copula per run (start time in the name):

- `N100_Frank_20261221_105634.csv`: raw rows, one per replication:
  `family, N, rho, theta, rep, ase_ELBC, ase_EQQ, ase_EC, ase_EBC` (ASE not scaled).
- `N100_Frank_20261221_105634_summary.csv`: one row per rho: `rho, theta, reps`, then the mean ASE x 1e-4
  and its standard error for each estimator. It is rebuilt from the raw rows, also after a crash or resume.

Progress prints to the terminal. To continue an interrupted run:
`python run_frank.py --N 100 --reps 100 --resume results/N100_Frank_<time>.csv`
(refused if the file is another family or N). Seeds depend only on (seed, family, N, rho, rep).
