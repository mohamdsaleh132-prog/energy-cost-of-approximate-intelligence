"""Checkpoint 2 tests: the GPU/torch backend must agree with the CPU baseline.

A faster backend is only useful if it computes the same thing. These tests run
the same integration on NumPy and on each torch device and assert the
trajectories match. Tests skip cleanly if torch (or a GPU) isn't installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from partsim import NumpyBackend
from partsim.config import SimConfig
from partsim.engine import Simulation

torch = pytest.importorskip("torch")

from partsim.backends_torch import TorchBackend, get_device  # noqa: E402


def _numpy_reference(cfg):
    return Simulation(cfg, backend=NumpyBackend()).run()


def _torch_run(cfg, device, dtype=torch.float64):
    """Mirror Simulation.run() on a torch device, returning a numpy history."""
    pos0, vel0 = cfg.sample_initial_state()
    pos = torch.tensor(pos0, dtype=dtype, device=device)
    vel = torch.tensor(vel0, dtype=dtype, device=device)
    accel = torch.tensor(cfg.accel, dtype=dtype, device=device)
    backend = TorchBackend(device)

    history = [pos.cpu().numpy().copy()]
    for _ in range(cfg.n_steps):
        pos, vel = backend.step(pos, vel, accel, cfg.dt)
        history.append(pos.cpu().numpy().copy())
    return np.stack(history)


def test_torch_cpu_matches_numpy():
    cfg = SimConfig(n_particles=16, n_steps=150, dt=0.01, seed=3)
    ref = _numpy_reference(cfg)
    got = _torch_run(cfg, torch.device("cpu"))
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-9)


def test_torch_gpu_matches_numpy():
    device = get_device()
    if device.type == "cpu":
        pytest.skip("no GPU (mps/cuda) device available")
    cfg = SimConfig(n_particles=16, n_steps=150, dt=0.01, seed=3)
    ref = _numpy_reference(cfg)
    # MPS has no float64; run the GPU path in float32 with a looser tolerance.
    dtype = torch.float32 if device.type == "mps" else torch.float64
    tol = 1e-3 if dtype == torch.float32 else 1e-4
    got = _torch_run(cfg, device, dtype=dtype)
    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


def test_backend_step_no_mutation_torch():
    pos = torch.tensor([[1.0, 2.0]])
    vel = torch.tensor([[3.0, 4.0]])
    accel = torch.tensor([0.0, -9.81])
    pos_c, vel_c = pos.clone(), vel.clone()
    TorchBackend("cpu").step(pos, vel, accel, 0.01)
    assert torch.equal(pos, pos_c)
    assert torch.equal(vel, vel_c)
