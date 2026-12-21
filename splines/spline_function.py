"""Bivariate and trivariate tensor-product splines of Dong, Ji, and Sorokina."""

from itertools import product

import numpy as np

from .vertex_grid import VertexGrid


# Spline construction and evaluation
class SplineFunction:
    """Construct a spline from values on a uniform vertex grid.

    Degree 1 gives the piecewise multilinear interpolant. Degree 2 gives
    the C1 piecewise multiquadratic quasi-interpolant using locally averaged
    Bernstein-Bezier coefficients; it generally does not interpolate the
    input values. Degree is the polynomial degree in each coordinate.

    Accept a VertexGrid or a finite square or cubic array. Infer dimension
    from the array rank (2 or 3) and use the domain [0, 1]^dimension. The vertex
    values are copied. k counts intervals per axis, and n is an alias for k.
    Copula properties are not checked for either construction."""

    def __init__(self, vertex_grid, *, degree):
        """Copy vertex values and construct coefficients for keyword-only degree 1 or 2."""
        if (
            isinstance(degree, (bool, np.bool_))
            or not isinstance(degree, (int, np.integer))
            or degree not in (1, 2)
        ):
            raise ValueError("degree must be the integer 1 or 2")
        self.degree = int(degree)
        grid = vertex_grid if isinstance(vertex_grid, VertexGrid) else VertexGrid(vertex_grid)
        self.vertex_values = grid.values.copy()
        self.dimension = self.vertex_values.ndim
        # k counts intervals; n is the compatibility alias.
        self.k = self.n = grid.k
        # L uses the vertex values directly; Q uses the weighted coefficient rule (eq:main).
        self.coefficients = (
            self.vertex_values if self.degree == 1 else quadratic_coefficients(self.vertex_values)
        )

    def __call__(self, x=None, y=None, z=None, *, point=None, cell=None, debug=False):
        """Evaluate at one point or broadcast-compatible coordinate arrays.

        Supply separate x, y (and z in 3D), a coordinate sequence as the
        first argument, or point=(x, y[, z]). Coordinate sequences have one
        entry per axis; an (N, dimension) array of row-wise points must be
        unpacked by columns. All coordinates must be finite and in [0, 1].

        cell optionally selects one cell for all evaluation points, using
        dimension zero-based indices in 0,...,k-1. Every point must lie in
        that cell, allowing a tolerance of 1e-12 in scaled coordinates.
        Either adjacent cell is valid on a shared face. By default each axis
        uses min(floor(k*x), k-1), so 1 selects the last cell.

        Return a NumPy array with the broadcast shape (a zero-dimensional
        array for scalar coordinates). debug=True prints coefficients, weights,
        and contributions and requires scalar coordinates."""
        coords = _prepare_coordinates(x, y, z, point, self.dimension)
        if debug and coords[0].ndim != 0:
            raise ValueError("debug requires a single point with scalar coordinates")

        cell_indices = self._cell_indices(coords, cell)
        # Local coordinates: t=k*x-i=1-lambda_i.
        local = [x_axis * self.k - index for x_axis, index in zip(coords, cell_indices)]
        basis = [_bernstein_basis(t, self.degree) for t in local]
        result = np.zeros(coords[0].shape)
        terms = [] if debug else None
        for offsets in product(range(self.degree + 1), repeat=self.dimension):
            # Quadratic indices include both knots and midpoints.
            coefficient_indices = tuple(
                self.degree * index + offset for index, offset in zip(cell_indices, offsets)
            )
            weight = basis[0][offsets[0]]
            for axis in range(1, self.dimension):
                weight = weight * basis[axis][offsets[axis]]
            coefficient = self.coefficients[coefficient_indices]
            contribution = coefficient * weight
            result += contribution
            if debug:
                terms.append((coefficient_indices, coefficient, weight, contribution))
        if debug:
            _print_evaluation(coords, cell_indices, local, basis, terms, result, self.degree)
        return result

    def _cell_indices(self, coords, cell):
        """Locate cells, or validate one supplied cell containing all points."""
        if cell is None:
            # The right endpoint belongs to the final cell.
            return [np.minimum((v * self.k).astype(int), self.k - 1) for v in coords]

        supplied = np.asarray(cell)
        if (
            supplied.shape != (self.dimension,)
            or not np.isfinite(supplied).all()
            or np.any(supplied != supplied.astype(int))
            or np.any((supplied < 0) | (supplied >= self.k))
        ):
            raise ValueError(f"cell must contain {self.dimension} valid integer indices")

        # Both adjacent cells are valid on a shared face.
        tolerance = 1e-12
        indices = supplied.astype(int)
        for coordinate, index in zip(coords, indices):
            scaled = coordinate * self.k
            if np.any((scaled < index - tolerance) | (scaled > index + 1 + tolerance)):
                raise ValueError("point lies outside the requested cell")
        return [np.full(coords[0].shape, i) for i in indices]


# Coordinate handling and Bernstein basis
def _prepare_coordinates(x, y, z, point, dimension):
    """Unpack coordinates by axis, broadcast them, and require finite values in [0, 1]."""
    if point is not None:
        if any(v is not None for v in (x, y, z)):
            raise ValueError("provide coordinates or point, not both")
        values = tuple(point)
    elif y is None and z is None and x is not None:
        values = tuple(x)
    else:
        values = (x, y) if dimension == 2 and z is None else (x, y, z)
    if len(values) != dimension or any(v is None for v in values):
        raise ValueError(f"{dimension} coordinates are required")
    coords = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in values])
    if any(np.any(~np.isfinite(v) | (v < 0) | (v > 1)) for v in coords):
        raise ValueError("coordinates must lie in [0, 1]")
    return coords


def _bernstein_basis(t, degree):
    """Return Bernstein basis values of degree 1 or 2 at local coordinates t."""
    if degree == 1:
        return [1 - t, t]
    elif degree == 2:
        return [(1 - t) ** 2, 2 * t * (1 - t), t**2]


# Single-point evaluation trace
def _print_evaluation(coords, cell_indices, local, basis, terms, result, degree):
    """Print the cell, basis weights, and coefficient contributions for a single point."""
    print("cell:", tuple(int(i) for i in cell_indices))
    print("point:", tuple(float(v) for v in coords))
    print("degree:", degree)
    for axis, (t, weights) in enumerate(zip(local, basis)):
        print(f"axis {axis}: t={float(t):.17g}, basis={tuple(float(w) for w in weights)}")
    print("\ncoefficient indices: " + ("vertex grid knots" if degree == 1 else "doubled grid"))
    print(f"{'index':<14} {'coefficient':>23} {'weight':>23} {'contribution':>23}")
    for location, coefficient, weight, contribution in terms:
        index = tuple(int(i) for i in location)
        print(
            f"{str(index):<14} {float(coefficient):23.17g} "
            f"{float(weight):23.17g} {float(contribution):23.17g}"
        )
    print(f"result = {float(result):.17g}")


# Quadratic coefficient masks
def quadratic_coefficients(values):
    """Compute the quadratic Bernstein-Bezier coefficient array from vertex values.

    Expect a numeric NumPy array of shape (k + 1,)*d, with d=2 or 3 and
    k>=1, as validated by VertexGrid. Return shape (2*k + 1,)*d.
    Index r labels the coefficient at r/(2*k), not a sampled value.

    Apply masks along each axis: preserve endpoints, average adjacent
    values at odd indices (interval midpoints), and use weights (1, 2, 1)/4
    at interior even indices (knots). This is the local weighted coefficient
    rule in the manuscript (eq:main). The input is not modified."""
    result = values.copy()
    for axis in range(values.ndim):
        source = np.moveaxis(result, axis, 0)
        result = np.moveaxis(_quadratic_axis(source), 0, axis)
    return result


def _quadratic_axis(source):
    """Apply the quadratic coefficient masks along the first axis."""
    k = source.shape[0] - 1
    target = np.empty((2 * k + 1,) + source.shape[1:])
    # Boundary values.
    target[0], target[-1] = source[0], source[-1]
    # Midpoint averages (odd indices).
    target[1::2] = (source[:-1] + source[1:]) / 2
    # Interior-knot averages (even indices).
    target[2:-1:2] = (source[:-2] + 2 * source[1:-1] + source[2:]) / 4
    return target
