"""Function values on uniform vertex grids in the unit square or cube."""

import numpy as np


# Vertex-grid construction
class VertexGrid:
    """Function values at the vertices of a uniform grid on [0, 1]^d.

    The dimension d is 2 or 3. An array of shape (k + 1,)*d stores
    values[c] at the vertex c/k, with k intervals along each axis.
    Coordinates are implicit. The grid stores a floating-point copy of the values.
    No copula properties are checked.

    Construct directly from a square or cubic array, evaluate a function with
    from_function, or compute rank-based empirical values with from_sample.
    The compatibility alias n counts intervals per axis just like k.
    Use values.ndim for the dimension."""

    def __init__(self, values):
        """Copy finite values from a square or cubic array with at least two nodes per axis."""
        values = np.asarray(values, dtype=float)
        if values.ndim not in (2, 3) or len(set(values.shape)) != 1 or values.shape[0] < 2:
            raise ValueError(
                "vertex grid must form a square or cubic array with at least two nodes per axis"
            )
        if not np.isfinite(values).all():
            raise ValueError("vertex grid must be finite")
        self.values = values.copy()
        self.k = self.n = values.shape[0] - 1

    @classmethod
    def from_function(cls, function, k, *, dimension=None):
        """Evaluate a function at every vertex c/k of a uniform grid.

        k is a positive integer counting intervals per axis. The function
        receives one coordinate array per axis, using indexing="ij", and must
        return finite values broadcastable to shape (k + 1,)*dimension.
        dimension must be 2 or 3; it defaults to function.dimension when
        available. An explicit dimension must agree with that attribute."""
        k = positive_integer(k, "k")
        function_dimension = getattr(function, "dimension", None)
        if dimension is None:
            dimension = function_dimension
        if (
            isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer))
            or dimension not in (2, 3)
        ):
            raise ValueError("provide dimension=2 or 3 for a function without dimension")
        if function_dimension is not None and function_dimension != dimension:
            raise ValueError("dimension conflicts with the function's dimension")

        knots = np.linspace(0, 1, k + 1)
        axes = np.meshgrid(*([knots] * int(dimension)), indexing="ij")
        return cls(np.broadcast_to(function(*axes), axes[0].shape))

    @classmethod
    def from_sample(cls, observations, k=None):
        """Compute rank-based empirical copula values on a uniform grid.

        observations has shape (N, 2) or (N, 3), with N >= 2, finite values,
        and no ties within any coordinate. Replace each coordinate by its
        rank/N. Then values[c] is the fraction of transformed observations at or
        below c/k in every coordinate. The positive integer k
        defaults to N. Marginal grid values are floor(N*c_i/k)/N, so exact
        uniform margins are guaranteed when k divides N, including k=N."""
        ranks = _sample_ranks(observations)
        size, dimension = ranks.shape
        k = size if k is None else positive_integer(k, "k")
        # Use integer ceil(k*rank/N) to avoid rounding at knots.
        bins = (ranks * k + size - 1) // size
        counts = np.zeros((k + 1,) * dimension)
        np.add.at(counts, tuple(bins.T), 1)
        # Cumulative sums turn bin counts into joint counts at each vertex.
        for axis in range(dimension):
            counts = counts.cumsum(axis=axis)
        return cls(counts / size)

    @property
    def shape(self):
        """Shape (k + 1,)*d of the stored vertex values, for d equal to 2 or 3."""
        return self.values.shape


# Sample validation and marginal ranks
def _sample_ranks(observations):
    """Return integer ranks 1 through N by coordinate; reject nonfinite values and marginal ties."""
    observations = np.asarray(observations, dtype=float)
    if observations.ndim != 2 or observations.shape[1] not in (2, 3):
        raise ValueError("observations must have shape (N, 2) or (N, 3)")
    size = len(observations)
    if size < 2 or not np.isfinite(observations).all():
        raise ValueError("at least two finite observations are required")
    ranks = np.empty(observations.shape, dtype=np.int64)
    rank_values = np.arange(1, size + 1)
    for axis, column in enumerate(observations.T):
        order = np.argsort(column)
        sorted_column = column[order]
        if np.any(sorted_column[1:] == sorted_column[:-1]):
            raise ValueError("the empirical copula assumes no marginal ties")
        ranks[order, axis] = rank_values
    return ranks


# Shared integer validation
def positive_integer(value, name):
    """Return a positive integer as an int, accepting integral floats and rejecting booleans."""
    if (
        isinstance(value, (bool, np.bool_))
        or not np.isscalar(value)
        or not np.isfinite(value)
        or value < 1
        or int(value) != value
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
