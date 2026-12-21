"""Euler and Heun solvers for the flow ODE dx/dt = v(x, t), from t = 0 (noise) to t = 1 (data).

Both solvers use a uniform time grid. A solver is compared at an equal number of velocity
evaluations (NFE): Euler makes one evaluation per step and Heun makes two, so Heun with NFE = n
takes n / 2 steps. The functions work for NumPy arrays and for PyTorch tensors alike.
"""

SOLVERS = ("euler", "heun")


def steps_for(solver, nfe):
    """Return the number of steps that a solver takes for a given NFE."""
    if solver == "euler":
        return nfe
    if solver == "heun":
        if nfe < 2 or nfe % 2 != 0:
            raise ValueError(f"Heun needs an even NFE of at least 2, got {nfe}.")
        return nfe // 2
    raise ValueError(f"Unknown solver {solver!r}; expected one of {SOLVERS}.")


def integrate(velocity, x0, nfe, solver):
    """Integrate from x0 at t = 0 to t = 1 and return the end points.

    velocity(x, t) returns the velocity at points x and time t. Heun's method evaluates the
    velocity again at the end of each step, including t = 1, and averages the two slopes.
    """
    steps = steps_for(solver, nfe)
    h = 1.0 / steps
    x = x0
    for k in range(steps):
        t = k * h
        v = velocity(x, t)
        if solver == "euler":
            x = x + h * v
        else:
            v_end = velocity(x + h * v, t + h)
            x = x + 0.5 * h * (v + v_end)
    return x
