"""Batched ASE evaluation on a uniform grid in the unit square or cube."""

import numpy as np

from .vertex_grid import positive_integer


def evaluation_batches(resolution=21, interior=True, batch_size=32768, *, dimension=3):
    """Yield one coordinate array per axis in each batch of grid points.

    Resolution counts both endpoints. With interior=True, omit 0 and 1
    along each axis before forming the Cartesian product.
    """
    resolution = positive_integer(resolution, "resolution")
    batch_size = positive_integer(batch_size, "batch_size")
    if resolution < 3:
        raise ValueError("resolution must be at least 3")
    if not isinstance(dimension, (int, np.integer)) or dimension not in (2, 3):
        raise ValueError("dimension must be 2 or 3")

    axis = np.linspace(0, 1, resolution)
    if interior:
        axis = axis[1:-1]

    # Unravel just this batch of flat indices instead of building a meshgrid.
    shape = (len(axis),) * int(dimension)
    point_count = len(axis) ** int(dimension)
    for start in range(0, point_count, batch_size):
        stop = min(start + batch_size, point_count)
        indices = np.unravel_index(np.arange(start, stop), shape)
        yield tuple(axis[i] for i in indices)


def approx_error(spline, truth, resolution=21, interior=True, batch_size=32768):
    """Compare spline and truth on a uniform grid using bounded batches.

    Both callables receive one array per axis. Use spline.dimension when
    available, otherwise assume three dimensions. Return the sample count,
    average squared error (ASE), RMSE, and mean and maximum absolute errors.
    """
    dimension = getattr(spline, "dimension", 3)
    batches = evaluation_batches(resolution, interior, batch_size, dimension=dimension)
    squared_sum = absolute_sum = max_absolute = 0.0
    count = 0
    for points in batches:
        difference = spline(*points) - truth(*points)
        absolute_error = np.abs(difference)
        squared_sum += np.sum(difference**2)
        absolute_sum += np.sum(absolute_error)
        max_absolute = max(max_absolute, float(np.max(absolute_error)))
        count += difference.size

    ase = squared_sum / count
    return {
        "number_points_sampled": count,
        "ase": float(ase),
        "rmse": float(np.sqrt(ase)),
        "mean_absolute_error": float(absolute_sum / count),
        "max_absolute_error": max_absolute,
    }
