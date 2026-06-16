"""Simulation configuration.

A `SimConfig` fully describes a run: the physical constants, the time
discretization, how many particles to simulate, and how their initial
conditions are sampled. Initial conditions are drawn from a seeded RNG so a
run is reproducible from the config alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SimConfig:
    # Physics
    gravity: tuple[float, float] = (0.0, -9.81)  # constant acceleration (m/s^2)

    # Time discretization. `dt` is the integration step; the discrete
    # integrator approaches the continuous (analytic) solution as dt -> 0.
    dt: float = 0.01
    n_steps: int = 200

    # Particle population
    n_particles: int = 12

    # Initial-condition sampling ranges (a projectile "fan" launched from the
    # origin region). Velocities span a spread of launch angles/speeds so the
    # visualization shows a spray of parabolic arcs.
    x0_range: tuple[float, float] = (0.0, 0.0)
    y0_range: tuple[float, float] = (0.0, 0.0)
    speed_range: tuple[float, float] = (8.0, 14.0)
    angle_range_deg: tuple[float, float] = (35.0, 80.0)

    # World bounds, used only for plotting limits.
    bounds: tuple[float, float, float, float] = (-1.0, 30.0, -1.0, 12.0)  # xmin,xmax,ymin,ymax

    # Optional floor collision. Off by default so the analytic closed form
    # remains an exact reference for the integrator (free flight). Turn on for
    # a livelier demo animation.
    floor_bounce: bool = False
    restitution: float = 0.7
    floor_y: float = 0.0

    seed: int = 0

    def sample_initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos, vel) arrays of shape (n_particles, 2)."""
        rng = np.random.default_rng(self.seed)
        n = self.n_particles

        x0 = rng.uniform(*self.x0_range, size=n)
        y0 = rng.uniform(*self.y0_range, size=n)
        pos = np.stack([x0, y0], axis=1).astype(np.float64)

        speed = rng.uniform(*self.speed_range, size=n)
        angle = np.deg2rad(rng.uniform(*self.angle_range_deg, size=n))
        vel = np.stack([speed * np.cos(angle), speed * np.sin(angle)], axis=1).astype(np.float64)

        return pos, vel

    @property
    def accel(self) -> np.ndarray:
        return np.asarray(self.gravity, dtype=np.float64)
