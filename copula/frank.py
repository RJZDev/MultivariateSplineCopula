"""Bivariate and trivariate Frank copula."""

import numpy as np

from splines.vertex_grid import positive_integer
from .base import Copula, _scalar


class FrankCopula(Copula):
    """Frank copula with independence at theta = 0.

    The 3D CDF composes two bivariate CDFs. Sampling uses a shared
    logarithmic-series frailty. Negative theta is supported only in 2D
    by reflecting the second margin in both the CDF and the sample.
    """

    family = "frank"

    def __init__(self, theta, *, dimension):
        super().__init__(dimension=dimension)
        self.theta = _scalar(theta, "Frank theta")
        if self.dimension == 3 and self.theta < 0:
            raise ValueError("trivariate Frank theta must be nonnegative")

    def cdf(self, x, y, z=None):
        """Compose bivariate Frank CDFs to evaluate the third margin when present."""
        # Adding inverse generators gives C(a,b,c) = C(C(a,b),c).
        values = np.stack(self._coordinates(x, y, z))
        if self.theta == 0:
            return np.prod(values, axis=0)
        first, second = values[:2]
        # Reflecting the second margin gives C_{-theta}(a,b) = a - C_theta(a,1-b).
        if self.theta < 0:
            return first - _positive_pair(first, 1 - second, -self.theta)

        result = _positive_pair(first, second, self.theta)
        if self.dimension == 3:
            result = _positive_pair(result, values[2], self.theta)
        return result

    def sample(self, size, rng):
        """Draw `size` points via a shared logarithmic-series frailty."""
        size = positive_integer(size, "size")
        if self.theta == 0:
            return rng.random((size, self.dimension))
        theta = abs(self.theta)
        p = -np.expm1(-theta)
        if p == 1:
            raise ValueError("Frank theta is too large for floating-point logarithmic sampling")
        # Use -expm1 for 1 - p*exp(-E_i/V) when the product is close to one.
        frailty = rng.logseries(p, size=(size, 1))
        exponential = rng.exponential(size=(size, self.dimension))
        log_argument = np.log(p) - exponential / frailty
        if theta <= 1:
            sample = -np.log1p(-p * np.exp(-exponential / frailty)) / theta
        else:
            sample = -np.log(-np.expm1(log_argument)) / theta
        if self.theta < 0:
            sample[:, 1] = 1 - sample[:, 1]
        return sample


def _positive_pair(a, b, theta):
    """Evaluate a bivariate Frank CDF for positive theta."""
    # Use the direct log1p formula near independence; divide before multiplying
    # to avoid forming a product of two tiny quantities.
    if theta <= 1:
        argument = (np.expm1(-theta * a) / np.expm1(-theta)) * np.expm1(-theta * b)
        result = -np.log1p(argument) / theta
        return np.where(a == 1, b, np.where(b == 1, a, result))
    # Factor p - q(a)*q(b) = exp(-theta*lower) * scaled before taking logs.
    lower, upper = np.minimum(a, b), np.maximum(a, b)
    gap_factor = np.exp(-theta * (upper - lower))
    scaled = -np.expm1(-theta * (1 - lower)) + gap_factor * (-np.expm1(-theta * lower))
    result = lower + (np.log(-np.expm1(-theta)) - np.log(scaled)) / theta
    result = np.where(lower == 0, 0, result)
    return np.where(upper == 1, lower, result)
