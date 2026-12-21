# Multivariate Spline Copula

Preliminary Python code for bivariate and trivariate copulas and spline approximations. Experiment design is still in progress.

- `copula/`: copula families, sampling, empirical estimators, and Spearman parameter calibration.
- `splines/`: vertex grids, linear and quadratic splines, approximation errors, and a trivariate coefficient mask viewer.
- `notebooks/spline_demo.ipynb`: spline construction and evaluation examples.

## Setup

From the project root:

```sh
python -m pip install -r requirements.txt
```

For the notebook:

```sh
python -m pip install -r notebooks/requirements.txt
jupyter lab notebooks/spline_demo.ipynb
```

## Usage

```python
from copula import ClaytonCopula
from splines import VertexGrid, SplineFunction

copula = ClaytonCopula(theta=2.0, dimension=2)
grid = VertexGrid.from_function(copula, k=5)
spline = SplineFunction(grid, degree=2)
value = spline(0.2, 0.5)
```

Use `VertexGrid.from_sample(observations)` for sample data. Grids and splines infer dimension from the copula or sample. Degree 1 is multilinear interpolation; degree 2 is multiquadratic quasi-interpolation and generally does not reproduce vertex values. Spline construction does not enforce copula properties.

Launch the mask viewer:

```sh
python -m splines.coefficient_mask_viewer
```
