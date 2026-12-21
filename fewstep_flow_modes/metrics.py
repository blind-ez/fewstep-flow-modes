"""Metrics for generated actions. Every function takes an array a of shape (n, dim)."""

import numpy as np

from .mixture import OBSTACLE_HALF_WIDTH, mixture_cdf


def obstacle_hit_rate(a):
    """Fraction of samples with |a| < 0.5. A chunk (dim > 1) hits if any coordinate is inside."""
    return float(np.mean(np.any(np.abs(a) < OBSTACLE_HALF_WIDTH, axis=1)))


def mode_balance(a):
    """P(a > 0). For a chunk (dim > 1) we use the sign of the mean over its coordinates."""
    return float(np.mean(a.mean(axis=1) > 0))


def mode_switch_rate(a):
    """Fraction of chunks that have coordinates on both sides of zero."""
    return float(np.mean(np.any(a > 0, axis=1) & np.any(a < 0, axis=1)))


def w1_to_mixture(a, grid_step=1e-4):
    """One-dimensional Wasserstein-1 distance between the samples and the exact data distribution.

    W1 is the integral of |F_n(x) - F(x)| over x, where F_n is the empirical CDF of the samples
    and F is the exact CDF of the data. We integrate on a fine grid that covers the samples and
    the data.
    """
    if a.shape[1] != 1:
        raise ValueError("w1_to_mixture is defined for dim = 1 only.")
    samples = np.sort(a[:, 0])
    low = min(samples[0], -2.5) - 0.01
    high = max(samples[-1], 2.5) + 0.01
    x = np.arange(low, high, grid_step)
    empirical = np.searchsorted(samples, x, side="right") / samples.size
    return float(np.trapezoid(np.abs(empirical - mixture_cdf(x)), x))
