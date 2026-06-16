"""Simulation engine: a backend-agnostic driver over an N-particle population.

`engine.py` separates *what* a step does (the update rule) from *who* computes
it (the backend). CP1 ships a `NumpyBackend`; CP2 will add a `TorchBackend`
(MPS) implementing the same `Backend` protocol, and a future WebGPU/compute
shader can do likewise. The `Simulation` driver is backend-independent.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .config import SimConfig
from .integrators import semi_implicit_euler_step


class Backend(Protocol):
    """A compute backend that advances particle state by one timestep.

    Implementations operate on state arrays of shape (N, 2) and return new
    arrays of the same shape. Keeping `step` pure (no hidden state) is what
    lets us swap NumPy for GPU tensors later without touching the driver.
    """

    name: str

    def step(
        self, pos: np.ndarray, vel: np.ndarray, accel: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        ...


class NumpyBackend:
    """CPU backend: vectorized semi-implicit Euler over all particles at once."""

    name = "numpy-cpu"

    def step(self, pos, vel, accel, dt):
        return semi_implicit_euler_step(pos, vel, accel, dt)


def _apply_floor(pos, vel, floor_y, restitution):
    """Reflect particles that dipped below the floor (in-place-safe copy)."""
    below = pos[:, 1] < floor_y
    if np.any(below):
        pos = pos.copy()
        vel = vel.copy()
        pos[below, 1] = floor_y
        vel[below, 1] = -vel[below, 1] * restitution
    return pos, vel


class Simulation:
    """Holds particle state and rolls it forward, recording a trajectory.

    The recorded `history` has shape (n_steps + 1, N, 2): index 0 is the
    initial state, index k is the state after k integration steps.
    """

    def __init__(self, config: SimConfig, backend: Backend | None = None):
        self.config = config
        self.backend = backend if backend is not None else NumpyBackend()
        self.pos, self.vel = config.sample_initial_state()
        self.accel = config.accel

    def run(self) -> np.ndarray:
        cfg = self.config
        history = np.empty((cfg.n_steps + 1, cfg.n_particles, 2), dtype=np.float64)
        history[0] = self.pos

        pos, vel = self.pos, self.vel
        for k in range(1, cfg.n_steps + 1):
            # Acceleration may depend on velocity (quadratic drag). For the
            # frictionless case this is just constant gravity.
            accel = cfg.acceleration(vel)
            pos, vel = self.backend.step(pos, vel, accel, cfg.dt)
            if cfg.floor_bounce:
                pos, vel = _apply_floor(pos, vel, cfg.floor_y, cfg.restitution)
            history[k] = pos

        self.pos, self.vel = pos, vel
        return history
