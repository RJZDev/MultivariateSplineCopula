"""Pairwise Spearman correlation and copula parameter calibration."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

from splines.vertex_grid import positive_integer


def spearman_rho(copula, quadrature_order=64):
    """Evaluate rho=12*integral(C_12)-3 using fixed-order quadrature on the first two margins."""
    if copula.family == "comonotonic":
        return 1.0
    if copula.family == "countermonotonic":
        return -1.0
    if copula.family == "gaussian":
        return float(6 * np.arcsin(copula.correlation[0, 1] / 2) / np.pi)
    quadrature_order = positive_integer(quadrature_order, "quadrature_order")
    if quadrature_order < 2:
        raise ValueError("quadrature_order must be at least 2")
    nodes, weights = roots_legendre(quadrature_order)
    points, weights = (nodes + 1) / 2, weights / 2
    # Batch rows so refinement does not require a full order-by-order array.
    integral = 0.0
    y = points[None, :]
    for start in range(0, quadrature_order, 128):
        x = points[start:start + 128, None]
        # Fix the third coordinate at 1 to integrate the first two margins.
        values = copula(x, y) if copula.dimension == 2 else copula(x, y, 1)
        integral += weights[start:start + 128] @ values @ weights
    return float(12 * integral - 3)


def parameter_for_spearman(copula_class, target_rho, quadrature_order=400):
    """Calibrate a bivariate parameter to a target Spearman correlation.

    Invert the Gaussian formula directly. For the other families, bracket
    the root from independence and solve with Brent's method. Double the
    integration order up to three times per evaluation; reject unresolved
    quadrature instead of returning an unverified parameter.
    """
    target_rho = float(target_rho)
    if not np.isfinite(target_rho) or not -1 < target_rho < 1:
        raise ValueError("target_rho must lie in (-1, 1)")
    family = getattr(copula_class, "family", None)
    if family not in ("frank", "gumbel", "clayton", "gaussian"):
        raise TypeError("unsupported copula family")
    if family in ("gumbel", "clayton") and target_rho < 0:
        raise ValueError("Gumbel and Clayton require nonnegative dependence")
    if family == "gaussian":
        return float(2 * np.sin(np.pi * target_rho / 6))
    if target_rho == 0:
        return 1.0 if family == "gumbel" else 0.0

    # Only bivariate Frank can have a negative target at this point.
    sign = -1.0 if target_rho < 0 else 1.0
    target = abs(target_rho)
    quadrature_order = positive_integer(quadrature_order, "quadrature_order")
    tolerance = min(1e-10, (1 - target) * 1e-3)

    def residual(magnitude):
        model = copula_class(sign * magnitude, dimension=2)
        previous = spearman_rho(model, quadrature_order)
        for factor in (2, 4, 8):
            current = spearman_rho(model, quadrature_order * factor)
            if np.isfinite(current) and abs(current - previous) <= tolerance:
                return abs(current) - target
            previous = current
        raise RuntimeError("Spearman quadrature did not converge; increase quadrature_order")

    lower = 1.0 if family == "gumbel" else 0.0
    upper = lower + 1.0
    while residual(upper) < 0:
        upper *= 2
    root = brentq(residual, lower, upper, xtol=1e-12, rtol=1e-12)
    if abs(residual(root)) > tolerance:
        raise RuntimeError("Spearman calibration did not reach the requested accuracy")
    return sign * root
