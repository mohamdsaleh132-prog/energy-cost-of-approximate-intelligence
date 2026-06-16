"""Analytic (closed-form) particle motion under constant acceleration.

This is the continuous-calculus solution that the discrete numerical
integrator in `integrators.py` approximates. For constant acceleration `a`:

    position(t) = x0 + v0 * t + 0.5 * a * t^2
    velocity(t) = v0 + a * t

These come from integrating acceleration twice with respect to time. In CP1
they serve as the exact reference used to prove the integrator is correct.
All functions are vectorized over a population of particles.
"""

from __future__ import annotations

import numpy as np


def analytic_position(pos0: np.ndarray, vel0: np.ndarray, accel: np.ndarray, t: float) -> np.ndarray:
    """Closed-form position at time `t`. pos0/vel0 are (N, 2); accel is (2,)."""
    return pos0 + vel0 * t + 0.5 * accel * (t * t)


def analytic_velocity(vel0: np.ndarray, accel: np.ndarray, t: float) -> np.ndarray:
    """Closed-form velocity at time `t`."""
    return vel0 + accel * t


def analytic_trajectory(
    pos0: np.ndarray, vel0: np.ndarray, accel: np.ndarray, dt: float, n_steps: int
) -> np.ndarray:
    """Closed-form positions sampled on the same time grid as the integrator.

    Returns an array of shape (n_steps + 1, N, 2) where index k corresponds to
    time t = k * dt (k = 0 is the initial state).
    """
    times = np.arange(n_steps + 1) * dt
    # Broadcast: (T,1,1) over (N,2) -> (T,N,2)
    t = times[:, None, None]
    return pos0[None] + vel0[None] * t + 0.5 * accel[None, None, :] * (t * t)


def apex_time(vel0_y: float, g: float) -> float:
    """Time to reach the top of the arc for a projectile (vertical launch speed
    `vel0_y`, gravitational acceleration magnitude `g`). Useful as a physics
    sanity check: t_apex = v0_y / g."""
    return vel0_y / g
