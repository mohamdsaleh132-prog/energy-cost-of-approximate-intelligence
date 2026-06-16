"""CPU-vs-GPU benchmark for the parallel particle update.

Measures wall-time to advance N particles by `n_steps` integration steps, for a
growing population N, on each available backend. Because particle updates are
embarrassingly parallel, the GPU should pull ahead as N grows large enough to
saturate it — that crossover is the hardware-efficiency story.

Fairness notes (kept honest on purpose):
  * All backends use float32 so CPU isn't penalized with float64.
  * The integration loop keeps state on-device; no per-step host<->device copy.
  * GPU work is synchronized before the timer stops (kernels are async).
  * We report the best of several repeats after warmup runs (excludes one-time
    allocation / kernel-compilation costs).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .engine import NumpyBackend

DEFAULT_PARTICLE_COUNTS = (10**3, 10**4, 10**5, 10**6, 4 * 10**6)
DEFAULT_N_STEPS = 100
GRAVITY = (0.0, -9.81)


def _make_numpy_state(n, seed):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((n, 2)).astype(np.float32)
    vel = rng.standard_normal((n, 2)).astype(np.float32)
    accel = np.asarray(GRAVITY, dtype=np.float32)
    return pos, vel, accel


def _make_torch_state(n, device, seed):
    import torch

    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 2, generator=g, dtype=torch.float32).to(device)
    vel = torch.randn(n, 2, generator=g, dtype=torch.float32).to(device)
    accel = torch.tensor(GRAVITY, dtype=torch.float32, device=device)
    return pos, vel, accel


def _run_loop(backend, pos, vel, accel, dt, n_steps):
    for _ in range(n_steps):
        pos, vel = backend.step(pos, vel, accel, dt)
    return pos, vel


def time_backend(backend, n_particles, n_steps, dt=0.01, repeats=3, warmup=1, seed=0) -> float:
    """Return the best (minimum) wall-time in seconds over `repeats` runs."""
    is_torch = backend.name.startswith("torch")
    if is_torch:
        from .backends_torch import synchronize

        device = backend.device
        pos, vel, accel = _make_torch_state(n_particles, device, seed)
    else:
        device = None
        pos, vel, accel = _make_numpy_state(n_particles, seed)

    for _ in range(warmup):
        _run_loop(backend, pos, vel, accel, dt, n_steps)
        if is_torch:
            synchronize(device)

    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        _run_loop(backend, pos, vel, accel, dt, n_steps)
        if is_torch:
            synchronize(device)
        best = min(best, time.perf_counter() - t0)
    return best


def available_backends():
    """Return the backends to benchmark: NumPy CPU, Torch CPU, and the best GPU.

    Torch CPU is included so the speedup isolates 'CPU vs GPU' within one
    framework, separate from any NumPy-vs-Torch overhead difference.
    """
    backends = [NumpyBackend()]
    try:
        from .backends_torch import TorchBackend, get_device

        backends.append(TorchBackend("cpu"))
        gpu = get_device()
        if gpu.type != "cpu":
            backends.append(TorchBackend(gpu))
    except ImportError:
        pass
    return backends


@dataclass
class SweepResult:
    particle_counts: list[int]
    n_steps: int
    times: dict[str, list[float]] = field(default_factory=dict)  # name -> seconds per N
    baseline: str = "numpy-cpu"

    def speedup(self, name: str) -> list[float]:
        """Speedup of `name` over the baseline backend, per particle count."""
        base = self.times[self.baseline]
        return [b / t for b, t in zip(base, self.times[name])]

    def gpu_name(self) -> str | None:
        for name in self.times:
            if name in ("torch-mps", "torch-cuda"):
                return name
        return None


def run_sweep(
    particle_counts=DEFAULT_PARTICLE_COUNTS,
    n_steps=DEFAULT_N_STEPS,
    repeats=3,
    progress=False,
) -> SweepResult:
    backends = available_backends()
    result = SweepResult(particle_counts=list(particle_counts), n_steps=n_steps)
    for b in backends:
        result.times[b.name] = []
    for n in particle_counts:
        for b in backends:
            t = time_backend(b, n, n_steps, repeats=repeats)
            result.times[b.name].append(t)
            if progress:
                print(f"  N={n:>9,d}  {b.name:<11s}  {t*1e3:8.2f} ms")
    return result
