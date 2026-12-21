"""The two-mode target of Lecture 24, Example 3.3, and its exact velocities.

The data are X1 = S * 1 + MODE_STD * Z with P(S = +1) = P(S = -1) = 1/2, where 1 is the
all-ones vector and the same sign S is shared by every coordinate. With dim = 1 this is the
lecture's a ~ 1/2 N(-1, 0.1^2) + 1/2 N(+1, 0.1^2); with dim = 16 it is an action chunk whose
left or right choice is shared by all steps. The noise is X0 ~ N(0, I).
"""

import functools

import numpy as np
from scipy.special import ndtr

# Constants of Lecture 24, Example 3.3. They are not varied in this project.
MODE_CENTER = 1.0
MODE_STD = 0.1
OBSTACLE_HALF_WIDTH = 0.5


def sample_data(n, dim, rng):
    """Draw n data points of the given dimension. Returns an array of shape (n, dim)."""
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n, 1))
    return MODE_CENTER * signs + MODE_STD * rng.standard_normal((n, dim))


def exact_velocity(z, t):
    """Return u(z, t) = E[X1 - X0 | X_t = z] for the independent coupling (Lecture 24, slide 18).

    z has shape (n, dim) and t is a number in [0, 1]. Given the sign S, the pair (X1, X_t) is
    jointly Gaussian, so the conditional mean is linear in z. Averaging over S replaces S by its
    posterior mean m = E[S | X_t = z].
    """
    q = MODE_STD**2 * t**2 + (1.0 - t) ** 2
    projection = z.sum(axis=1, keepdims=True)
    m = np.tanh(t * MODE_CENTER * projection / q)
    gain = (MODE_STD**2 * t - (1.0 - t)) / q
    return MODE_CENTER * m + gain * (z - t * MODE_CENTER * m)


def mixture_cdf(a):
    """Return the CDF of the one-dimensional data distribution at a."""
    return 0.5 * ndtr((a + MODE_CENTER) / MODE_STD) + 0.5 * ndtr((a - MODE_CENTER) / MODE_STD)


def obstacle_mass():
    """Return P(|X1| < OBSTACLE_HALF_WIDTH) for the one-dimensional data, computed from the CDF."""
    return float(mixture_cdf(OBSTACLE_HALF_WIDTH) - mixture_cdf(-OBSTACLE_HALF_WIDTH))


def ot_map(x0, iterations=80):
    """Return the one-dimensional optimal transport map T(x0) = F^{-1}(Phi(x0)).

    T sends each noise quantile to the same data quantile, which is the optimal map for the
    squared distance in one dimension (Lecture 11, Theorem 1.6). The data distribution is
    symmetric, so T(-x) = -T(x). We solve F(a) = Phi(-|x0|) for a <= 0 by bisection, which keeps
    full precision in the tails, and then restore the sign.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    p = ndtr(-np.abs(x0))
    low = np.full_like(x0, -MODE_CENTER - 20.0 * MODE_STD)
    high = np.zeros_like(x0)
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        below = mixture_cdf(middle) < p
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    a = 0.5 * (low + high)
    # At x0 = 0 the target quantile is the median, which is exactly 0 by symmetry. Floating
    # point cannot resolve F(a) = 1/2 there, so we set it directly.
    a = np.where(p >= 0.5, 0.0, a)
    return np.where(x0 > 0, -a, a)


@functools.lru_cache(maxsize=1)
def ot_map_table(z_max=9.0):
    """Tabulate T on a grid that is very fine near z = 0, where T is almost a jump.

    Returns (z_grid, t_grid). Interpolating this table is much faster than the bisection in
    ot_map and agrees with it to about 1e-6; it is used during training and sampling.
    """
    fine = np.linspace(0.0, 1e-5, 20001)
    coarse = np.geomspace(1e-5, z_max, 200000)[1:]
    positive = np.concatenate([fine, coarse])
    z_grid = np.concatenate([-positive[::-1], positive[1:]])
    return z_grid, ot_map(z_grid)


def ot_map_interpolated(x0):
    """Return T(x0) by linear interpolation of ot_map_table."""
    z_grid, t_grid = ot_map_table()
    return np.interp(x0, z_grid, t_grid)


class ExactOTVelocity:
    """The exact velocity of the population OT coupling in one dimension.

    Under this coupling every path is the straight line x = (1 - t) z + t T(z) from its start z,
    and its velocity is T(z) - z. To evaluate the velocity at a point x and time t we find the
    start z of the path through x by inverting the increasing function z -> (1 - t) z + t T(z)
    on the table of ot_map_table with linear interpolation.
    """

    def __init__(self):
        self.z_grid, self.t_grid = ot_map_table()

    def __call__(self, x, t):
        if x.shape[1] != 1:
            raise ValueError("ExactOTVelocity is defined for dim = 1 only.")
        path_points = (1.0 - t) * self.z_grid + t * self.t_grid
        start = np.interp(x[:, 0], path_points, self.z_grid)
        target = np.interp(start, self.z_grid, self.t_grid)
        return (target - start)[:, None]
