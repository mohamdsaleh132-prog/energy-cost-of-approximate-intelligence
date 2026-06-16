"""PyTorch backend — the GPU-parallel path.

Particle updates are embarrassingly parallel: every particle applies the same
`v += a*dt; x += v*dt` independently. A GPU runs thousands of these lanes at
once. This backend implements the same `Backend` protocol as `NumpyBackend`
(see `engine.py`) but operates on torch tensors, so it can live on the GPU.

On this project's hardware (Apple M4) the GPU device is Metal/MPS. The same
code runs on CUDA or CPU by changing the device — `get_device()` picks the best
available. Keeping `step` a pure tensor op (no host<->device copies) is what
makes the on-device benchmark in `benchmark.py` fair.
"""

from __future__ import annotations

import torch


def get_device(prefer: str = "mps") -> torch.device:
    """Return the best available device, preferring `prefer` ('mps'/'cuda')."""
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Block until queued GPU work for `device` has finished.

    GPU kernels launch asynchronously; without a sync, timing measures only the
    launch, not the compute. Required for honest benchmarks.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class TorchBackend:
    """GPU/CPU backend using torch tensors. Implements the `Backend` protocol.

    `step` does not mutate its inputs and returns new tensors, mirroring
    `NumpyBackend` so the two are drop-in interchangeable and verifiable for
    parity.
    """

    def __init__(self, device: torch.device | str | None = None):
        if device is None:
            device = get_device()
        self.device = torch.device(device)
        self.name = f"torch-{self.device.type}"

    def step(self, pos, vel, accel, dt):
        new_vel = vel + accel * dt
        new_pos = pos + new_vel * dt
        return new_pos, new_vel
