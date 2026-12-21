"""N=100 experiment with all parameters built in. Run: python run_n100.py

Clayton, Gumbel, Gaussian and Frank in sequence (a crash in one does not stop the others),
N = 100 (spline grid k = N), 100 replications, pairwise Spearman rho = 0.0, 0.1, ..., 0.9 (the values in the bivariate tables),
grid (3N+1)^3 with the boundary removed. Results go to ../results as N<N>_<Family>_<start time>.csv plus a _summary.csv.
Edit the lines below to change anything.
"""
import sys

import run_experiment

N = 100
REPS = 100
RHO = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SEED = 20261221
COPULAS = ["clayton", "gumbel", "gaussian", "frank"]

if __name__ == "__main__":
    sys.argv = ["run_experiment.py", "--N", str(N), "--reps", str(REPS), "--seed", str(SEED),
                "--rho", *map(str, RHO), "--only", *COPULAS]
    run_experiment.main()
