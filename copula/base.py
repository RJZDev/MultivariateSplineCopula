"""Shared bivariate and trivariate copula interface and parameter validation."""

import numpy as np


def coordinates(*coords):
    """Broadcast finite unit-interval coordinates to a common shape."""
    values = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in coords])
    if any(np.any(~np.isfinite(v) | (v < 0) | (v > 1)) for v in values):
        raise ValueError("coordinates must lie in [0, 1]")
    return values


def _scalar(value, name):
    """Convert a finite scalar parameter to a Python float."""
    value = np.asarray(value, dtype=float)
    if value.ndim != 0 or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")
    return float(value)


class Copula:
    """Callable copula on a fixed two- or three-dimensional domain.

    Calling the object evaluates cdf(x, y[, z]) on broadcast coordinates.
    Subclasses implement cdf and sample(size, rng). The latter returns
    one observation per row in an array of shape (size, dimension).
    """

    def __init__(self, *, dimension):
        if (
            isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer))
            or dimension not in (2, 3)
        ):
            raise ValueError("dimension must be the integer 2 or 3")
        self.dimension = int(dimension)

    def __call__(self, x, y, z=None):
        return self.cdf(x, y, z)

    def _coordinates(self, x, y, z):
        """Validate the number and range of coordinates."""
        if (self.dimension == 2 and z is not None) or (self.dimension == 3 and z is None):
            raise ValueError(f"{self.dimension} coordinates are required")
        return coordinates(x, y) if self.dimension == 2 else coordinates(x, y, z)
