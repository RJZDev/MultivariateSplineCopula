"""Bivariate and trivariate Gaussian copula."""

from itertools import combinations, product

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr, ndtri

from splines.vertex_grid import positive_integer
from .base import Copula, _scalar


class GaussianCopula(Copula):
    """Gaussian copula with scalar equicorrelation or a correlation matrix.

    The CDF uses adaptive quadrature along R(t) = I + t(R - I), with
    estimated absolute error 1e-10. quadrature_order now limits adaptive
    subintervals (default 64). Sampling uses the Cholesky factor of R.
    """

    family = "gaussian"

    def __init__(self, rho, quadrature_order=64, *, dimension):
        super().__init__(dimension=dimension)
        self.rho, matrix = _correlation_matrix(rho, self.dimension)
        try:
            self._cholesky = np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError:
            raise ValueError("correlation matrix must be positive definite") from None
        self.correlation = matrix
        self.quadrature_order = positive_integer(quadrature_order, "quadrature_order")

    def cdf(self, x, y, z=None):
        """Gaussian-copula CDF, by adaptive quadrature along R(t) = I + t(R - I)."""
        values = np.stack(self._coordinates(x, y, z))
        shape = values.shape[1:]
        points = values.reshape(self.dimension, -1).T
        result = np.zeros(len(points))
        # Rows containing zero stay at zero. A coordinate of one drops out.
        positive = np.all(points > 0, axis=1)
        below_one = points < 1
        for pattern in product((False, True), repeat=self.dimension):
            active = np.array(pattern)
            mask = positive & np.all(below_one == active, axis=1)
            if not mask.any():
                continue

            margin_count = sum(pattern)
            if margin_count == 0:
                result[mask] = 1
                continue

            subset = points[np.ix_(mask, active)]
            if margin_count == 1:
                result[mask] = subset[:, 0]
            else:
                correlation = self.correlation[np.ix_(active, active)]
                result[mask] = self._normal_cdf(subset, correlation)
        return result.reshape(shape)

    def _normal_cdf(self, uniform, correlation):
        """Integrate pair derivatives from independence to the target correlation."""
        # At t = 0 the margins are independent, so the CDF starts at their product.
        quantiles = ndtri(uniform)
        value = uniform.prod(axis=1)
        dimension = uniform.shape[1]
        # Along R(t) = I + t*(R-I), each pair derivative is weighted by dr_ij/dt = R_ij.
        identity = np.eye(dimension)
        direction = correlation - identity
        pairs = [(i, j) for i, j in combinations(range(dimension), 2) if correlation[i, j] != 0]
        if not pairs:
            return value

        def integrand(t):
            current = identity + t * direction
            derivative = np.zeros(len(uniform))
            for i, j in pairs:
                derivative += correlation[i, j] * _pair_derivative(quantiles, current, i, j)
            return derivative

        integral, error, info = quad_vec(
            integrand, 0, 1, epsabs=1e-10, epsrel=1e-10, norm="max",
            limit=self.quadrature_order, full_output=True,
        )
        if not info.success or not np.isfinite(error):
            raise RuntimeError("Gaussian CDF integration did not converge; increase quadrature_order")
        return value + integral

    def sample(self, size, rng):
        """Draw `size` points: correlated normals (Cholesky) mapped through the normal CDF."""
        # Each draw is a row, so the transform Z = L @ epsilon uses L.T on the right.
        size = positive_integer(size, "size")
        normals = rng.standard_normal((size, self.dimension))
        return ndtr(normals @ self._cholesky.T)


def _correlation_matrix(rho, dimension):
    """Prepare scalar or matrix correlations."""
    value = np.asarray(rho, dtype=float)
    if value.ndim == 0:
        parameter = _scalar(rho, "Gaussian rho")
        if not -1 / (dimension - 1) < parameter < 1:
            raise ValueError(f"rho must lie in ({-1 / (dimension - 1):g}, 1) for dimension={dimension}")
        matrix = np.full((dimension, dimension), parameter)
        np.fill_diagonal(matrix, 1)
    else:
        matrix = value.copy()
        parameter = matrix.copy()
    if (
        matrix.shape != (dimension, dimension)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0)
        or not np.allclose(np.diag(matrix), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError(f"rho must be a symmetric {dimension}x{dimension} correlation matrix with unit diagonal")
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 1)
    return parameter, matrix


def _pair_derivative(quantiles, correlation, i, j):
    """Return the normal-CDF derivative with respect to one correlation."""
    dimension = quantiles.shape[1]
    pair = correlation[i, j]
    denominator = 1 - pair**2
    hi, hj = quantiles[:, i], quantiles[:, j]
    exponent = -(hi**2 - 2 * pair * hi * hj + hj**2) / (2 * denominator)
    density = np.exp(exponent) / (2 * np.pi * np.sqrt(denominator))
    if dimension == 2:
        return density

    # In 3D the pair density is multiplied by P(Z_k <= h_k | Z_i = h_i, Z_j = h_j).
    remaining = 3 - i - j  # Axis indices sum to 0 + 1 + 2.
    a, b = correlation[remaining, i], correlation[remaining, j]
    beta_i = (a - pair * b) / denominator
    beta_j = (b - pair * a) / denominator
    variance = 1 - a * beta_i - b * beta_j
    residual = quantiles[:, remaining] - beta_i * hi - beta_j * hj
    return density * ndtr(residual / np.sqrt(variance))
