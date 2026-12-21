"""Fréchet–Hoeffding copulas."""

import numpy as np

from splines.vertex_grid import positive_integer
from .base import Copula


class ComonotonicCopula(Copula):
    """Upper Fréchet–Hoeffding bound in two or three dimensions.

    The CDF is the minimum coordinate. Sampling repeats a single uniform
    draw across all margins of each observation.
    """

    family = "comonotonic"

    def cdf(self, x, y, z=None):
        """Return M(u) = min_i u_i."""
        values = self._coordinates(x, y, z)
        return np.minimum.reduce(values)

    def sample(self, size, rng):
        """Repeat one uniform draw across all margins of each observation."""
        size = positive_integer(size, "size")
        uniform = rng.random((size, 1))
        return np.repeat(uniform, self.dimension, axis=1)


class CountermonotonicCopula(Copula):
    """Lower Fréchet–Hoeffding bound, which is a copula only in 2D.

    The CDF is max(0, x + y - 1). Sampling pairs each uniform draw U
    with its reflection 1 - U.
    """

    family = "countermonotonic"

    def __init__(self, *, dimension):
        super().__init__(dimension=dimension)
        if self.dimension != 2:
            raise ValueError("the countermonotonic copula requires dimension=2")

    def cdf(self, x, y, z=None):
        """Return W(x, y) = max(0, x + y - 1)."""
        x, y = self._coordinates(x, y, z)
        # This ordering preserves W(x, 1) = x even when 1 + x rounds to 1.
        return np.maximum(0, np.minimum(x, y) - (1 - np.maximum(x, y)))

    def sample(self, size, rng):
        """Pair each uniform draw U with its reflection 1-U."""
        size = positive_integer(size, "size")
        uniform = rng.random(size)
        return np.column_stack((uniform, 1 - uniform))
