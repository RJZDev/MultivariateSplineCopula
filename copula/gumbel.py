"""Bivariate and trivariate Gumbel copula."""

import numpy as np

from splines.vertex_grid import positive_integer
from .base import Copula, _scalar


class GumbelCopula(Copula):
    """Gumbel copula with theta >= 1 and independence at theta = 1.

    The CDF scales the negative logarithms before raising them to theta.
    Sampling uses a shared positive stable frailty with index 1/theta.
    """

    family = "gumbel"

    def __init__(self, theta, *, dimension):
        super().__init__(dimension=dimension)
        self.theta = _scalar(theta, "Gumbel theta")
        if self.theta < 1:
            raise ValueError("Gumbel theta must be at least 1")

    def cdf(self, x, y, z=None):
        """C(u) = exp(-(sum (-log u_i)^theta)^(1/theta)); theta = 1 is independence."""
        values = np.stack(self._coordinates(x, y, z))
        if self.theta == 1:
            return np.prod(values, axis=0)
        # Scale the norm before exponentiation to avoid overflow at large theta.
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = -np.log(values)
            scale = logs.max(axis=0)
            scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1)
            power_sum = np.sum((logs / scale) ** self.theta, axis=0)
            norm = scale * power_sum ** (1 / self.theta)
        return np.exp(-norm)

    def sample(self, size, rng):
        """Sample via shared positive stable frailty."""
        size = positive_integer(size, "size")
        if self.theta == 1:
            return rng.random((size, self.dimension))
        alpha = 1 / self.theta
        log_frailty = _log_stable_frailty(alpha, size, rng)
        # Compute (E_i/V)^alpha in log space to avoid forming the stable draw V.
        draws = rng.exponential(size=(size, self.dimension))
        with np.errstate(over="ignore"):
            return np.exp(-np.exp(alpha * (np.log(draws) - log_frailty)))


def _log_stable_frailty(alpha, size, rng):
    """Draw one log frailty per row, shared across its margins."""
    # With A = angle and W = exponential,
    # V = sin(alpha*A) / sin(A)^(1/alpha)
    #     * [sin((1-alpha)*A) / W]^((1-alpha)/alpha).
    angle = rng.uniform(np.nextafter(0.0, 1.0), np.pi, size=(size, 1))
    exponential = rng.exponential(size=(size, 1))
    log_ratio = np.log(np.sin((1 - alpha) * angle)) - np.log(exponential)
    return (
        np.log(np.sin(alpha * angle))
        - np.log(np.sin(angle)) / alpha
        + (1 - alpha) / alpha * log_ratio
    )
