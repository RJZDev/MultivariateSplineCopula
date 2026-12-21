"""Bivariate and trivariate Independence copula."""

from splines.vertex_grid import positive_integer
from .base import Copula


class IndependenceCopula(Copula):
    """Independence copula in two or three dimensions.

    The CDF is the product of the coordinates. Sampling draws an
    independent uniform value for each margin of each observation.
    """

    family = "independence"

    def cdf(self, x, y, z=None):
        """C(u) = product of the u_i."""
        values = self._coordinates(x, y, z)
        result = values[0] * values[1]
        return result if self.dimension == 2 else result * values[2]

    def sample(self, size, rng):
        """Draw `size` independent uniform points."""
        size = positive_integer(size, "size")
        return rng.random((size, self.dimension))
