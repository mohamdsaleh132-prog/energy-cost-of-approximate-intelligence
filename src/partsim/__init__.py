"""partsim — 2D particle physics for the accuracy/energy/latency tradeoff study.

Checkpoint 1 surface: a CPU parametric particle simulator validated against the
closed-form physics, plus visualization.
"""

from .config import SimConfig
from .engine import Backend, NumpyBackend, Simulation
from .integrators import semi_implicit_euler_step
from .physics import analytic_position, analytic_trajectory, analytic_velocity

__version__ = "0.1.0"

__all__ = [
    "SimConfig",
    "Backend",
    "NumpyBackend",
    "Simulation",
    "semi_implicit_euler_step",
    "analytic_position",
    "analytic_velocity",
    "analytic_trajectory",
    "__version__",
]
