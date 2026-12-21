"""Bivariate and trivariate Clayton copula."""

import numpy as np

from splines.vertex_grid import positive_integer
from .base import Copula, _scalar


class ClaytonCopula(Copula):
    """Clayton copula with theta >= 0 and independence at theta = 0.

    The CDF uses a scaled sum in log space to avoid overflow. Sampling
    uses one gamma frailty per observation, shared across margins.
    """

    family = "clayton"

    def __init__(self, theta, *, dimension):
        super().__init__(dimension=dimension)
        self.theta = _scalar(theta, "Clayton theta")
        if self.theta < 0:
            raise ValueError("Clayton theta must be nonnegative")

    def cdf(self, x, y, z=None):
        """C(u) = (sum u_i^-theta - (d-1))^(-1/theta); theta = 0 is independence."""
        values = np.stack(self._coordinates(x, y, z))
        if self.theta == 0:
            return np.prod(values, axis=0)
        # Factor out exp(scale) before summing so large u_i^(-theta) never form.
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = -self.theta * np.log(values)
            scale = np.max(logs, axis=0)
            # Near independence, sum expm1(logs) before log1p to avoid cancellation.
            small = scale <= 0.5
            log_sum = np.empty_like(scale)
            log_sum[small] = np.log1p(np.expm1(logs[:, small]).sum(axis=0))
            log_sum[~small] = scale[~small] + np.log(
                np.exp(logs[:, ~small] - scale[~small]).sum(axis=0)
                - (self.dimension - 1) * np.exp(-scale[~small])
            )
            result = np.exp(-log_sum / self.theta)
        return np.where(np.any(values == 0, axis=0), 0, result)

    def sample(self, size, rng):
        """Draw `size` points via a shared gamma frailty."""
        size = positive_integer(size, "size")
        if self.theta == 0:
            return rng.random((size, self.dimension))
        # For a < 1, Gamma(a) = Gamma(a+1) * U**(1/a) in distribution.
        # Keep shape*log(V) to avoid underflow in V and overflow in log(V).
        shape = 1 / self.theta
        if not np.isfinite(shape):
            raise ValueError("Clayton theta is too small for floating-point gamma sampling")
        if shape < 1:
            scaled_log_frailty = (
                shape * np.log(rng.gamma(shape + 1, size=(size, 1)))
                + np.log1p(-rng.random((size, 1)))
            )
        else:
            scaled_log_frailty = shape * np.log(rng.gamma(shape, size=(size, 1)))
        exponential = rng.exponential(size=(size, self.dimension))
        # shape*log(1 + E/V), evaluated as a scaled softplus.
        with np.errstate(divide="ignore", over="ignore"):
            difference = shape * np.log(exponential) - scaled_log_frailty
            exponent = np.maximum(difference, 0) + shape * np.log1p(
                np.exp(-np.abs(difference) / shape)
            )
        return np.exp(-exponent)
