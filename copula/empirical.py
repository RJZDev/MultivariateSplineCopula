"""Rank-based comparators for the simulation: empirical copula and empirical beta copula."""

import numpy as np
from scipy.special import betainc

from splines.vertex_grid import _sample_ranks
from .base import coordinates


class _RankEstimator:
    """Common input handling: ranks of a (N, 2) or (N, 3) sample, callable on coordinate arrays."""

    def __init__(self, observations):
        self.ranks = _sample_ranks(observations)
        self.size, self.dimension = self.ranks.shape

    def __call__(self, *coords):
        if len(coords) != self.dimension:
            raise ValueError(f"expected {self.dimension} coordinate arrays")
        arrays = coordinates(*coords)
        shape = arrays[0].shape
        points = np.stack([a.ravel() for a in arrays], axis=1)
        return self._evaluate(points).reshape(shape)


class EmpiricalCopula(_RankEstimator):
    """C_N(u) = fraction of observations with rank_j/N <= u_j in every coordinate."""

    def _evaluate(self, points):
        below = (self.ranks / self.size)[None, :, :] <= points[:, None, :]
        return below.all(axis=2).mean(axis=1)


class EmpiricalBetaCopula(_RankEstimator):
    """C(u) = (1/N) sum_i prod_j F_{N,R_ij}(u_j), with F_{N,r} the Beta(r, N-r+1) distribution function."""

    def _evaluate(self, points):
        shape_a = self.ranks[None, :, :].astype(float)
        shape_b = (self.size - self.ranks + 1)[None, :, :].astype(float)
        product = betainc(shape_a, shape_b, points[:, None, :]).prod(axis=2)
        return product.mean(axis=1)
