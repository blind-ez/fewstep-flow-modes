"""Ways to pair noise X0 with data X1 for flow matching training.

independent    X0 and X1 are drawn separately (Lecture 06).
population_ot  X1 = T(X0) with the exact one-dimensional OT map T, so the pairs follow the
               optimal coupling of the two distributions (Lecture 11, Theorem 1.6).
minibatch_ot   X0 and X1 are drawn separately and then re-paired inside groups of B samples
               by an exact assignment on squared distances (Lecture 11, Algorithm 3.1). In one
               dimension the assignment is the sorted order.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .mixture import ot_map_interpolated, sample_data

COUPLINGS = ("independent", "population_ot", "minibatch_ot")


def _repair_group(x0, x1):
    """Return x1 reordered so that it is the optimal partner of x0 for squared distance."""
    if x0.shape[1] == 1:
        repaired = np.empty_like(x1)
        repaired[np.argsort(x0[:, 0])] = np.sort(x1, axis=0)
        return repaired
    cost = ((x0[:, None, :] - x1[None, :, :]) ** 2).sum(axis=2)
    _, columns = linear_sum_assignment(cost)
    return x1[columns]


def make_pairs(coupling, n, dim, rng, ot_batch_size=None):
    """Draw n pairs (x0, x1), each of shape (n, dim), under the given coupling."""
    x0 = rng.standard_normal((n, dim))
    if coupling == "independent":
        return x0, sample_data(n, dim, rng)
    if coupling == "population_ot":
        if dim != 1:
            raise ValueError("population_ot is implemented for dim = 1 only.")
        return x0, ot_map_interpolated(x0)
    if coupling == "minibatch_ot":
        if ot_batch_size is None or n % ot_batch_size != 0:
            raise ValueError(f"minibatch_ot needs an ot_batch_size that divides {n}, got {ot_batch_size}.")
        x1 = sample_data(n, dim, rng)
        for start in range(0, n, ot_batch_size):
            group = slice(start, start + ot_batch_size)
            x1[group] = _repair_group(x0[group], x1[group])
        return x0, x1
    raise ValueError(f"Unknown coupling {coupling!r}; expected one of {COUPLINGS}.")
