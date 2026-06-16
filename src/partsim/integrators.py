"""Discrete numerical integration of motion.

The continuous equations of motion are integrated by stepping time forward in
finite increments `dt`. This is the discrete counterpart of calculus
integration: each step accumulates `a*dt` into velocity and `v*dt` into
position. As dt -> 0 the discrete trajectory converges to the analytic one in
`physics.py`.

We use semi-implicit (symplectic) Euler, exactly as specified:

    v <- v + a * dt
    x <- x + v * dt   (using the already-updated v)

The step is a pure function over plain arrays so any backend (NumPy now,
PyTorch/MPS later, a compute shader eventually) can reuse the same update rule.
"""

from __future__ import annotations

import numpy as np


def semi_implicit_euler_step(
    pos: np.ndarray, vel: np.ndarray, accel: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Advance (pos, vel) by one step of size `dt`. Returns new (pos, vel).

    Does not mutate the inputs.
    """
    new_vel = vel + accel * dt
    new_pos = pos + new_vel * dt
    return new_pos, new_vel
