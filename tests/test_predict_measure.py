"""Checkpoint 3 tests: dataset shapes, the exact-integration predictor, FLOP
counting, and the measurement harness.

The torch-dependent tests skip cleanly if torch isn't installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from partsim.nn import DatasetSpec, make_dataset
from partsim.predictors import IntegratorPredictor


def test_dataset_shapes_and_relative_encoding():
    spec = DatasetSpec(n_history=4, horizon=10, n_trajectories=20, traj_len=60, seed=1)
    ds = make_dataset(spec)
    assert ds.windows.shape[1:] == (4, 2)
    assert ds.targets.shape[1] == 2
    assert ds.windows.shape[0] == ds.targets.shape[0]

    rel_in = ds.relative_inputs()
    assert rel_in.shape == (len(ds.windows), 8)
    # last point of each window is the origin after relative encoding
    rel_windows = rel_in.reshape(-1, 4, 2)
    np.testing.assert_allclose(rel_windows[:, -1, :], 0.0, atol=1e-6)


@pytest.mark.parametrize("drag", [0.0, 0.02])
def test_integrator_predictor_is_essentially_exact(drag):
    """The physics method reproduces the simulator (with or without drag)."""
    spec = DatasetSpec(n_history=4, horizon=10, n_trajectories=50, traj_len=80, dt=0.01,
                       drag_coeff=drag, seed=2)
    ds = make_dataset(spec)
    pred = IntegratorPredictor(accel=(0.0, -9.81), dt=spec.dt, horizon=spec.horizon,
                               drag_coeff=drag)
    out = pred.predict(ds.windows)
    rmse = np.sqrt(((out - ds.targets) ** 2).sum(axis=1).mean())
    assert rmse < 1e-9, f"integrator should be exact, got rmse={rmse}"


def test_drag_makes_dynamics_nonlinear():
    """With drag on, trajectories differ from the frictionless parabola, and a
    linear integrator that ignores drag is no longer exact."""
    spec = DatasetSpec(n_history=4, horizon=10, n_trajectories=30, traj_len=80, dt=0.01,
                       drag_coeff=0.05, seed=5)
    ds = make_dataset(spec)
    # An integrator that wrongly assumes no drag should now have real error.
    no_drag = IntegratorPredictor((0.0, -9.81), spec.dt, spec.horizon, drag_coeff=0.0)
    err = np.sqrt(((no_drag.predict(ds.windows) - ds.targets) ** 2).sum(axis=1).mean())
    assert err > 1e-3, f"drag should make the frictionless model inexact, err={err}"


def test_integrator_flop_count():
    pred = IntegratorPredictor(accel=(0.0, -9.81), dt=0.01, horizon=10, drag_coeff=0.0)
    assert pred.flops_per_prediction == 4 + 10 * 8
    drag_pred = IntegratorPredictor(accel=(0.0, -9.81), dt=0.01, horizon=10, drag_coeff=0.02)
    assert drag_pred.flops_per_prediction == 4 + 10 * 14


def test_mlp_flops_matches_hand_count():
    torch = pytest.importorskip("torch")
    from partsim.measure import mlp_flops
    from partsim.nn import PositionPredictor

    model = PositionPredictor(n_history=4, hidden=(8,))  # 8->? dims: [8,8,2]
    # Linear(8,8): 2*8*8 + 8 bias = 136 ; ReLU on 8 outputs = 8
    # Linear(8,2): 2*8*2 + 2 bias = 34
    expected = (2 * 8 * 8 + 8) + 8 + (2 * 8 * 2 + 2)
    assert mlp_flops(model, 4) == expected


def test_harness_returns_sane_results():
    torch = pytest.importorskip("torch")
    from partsim.measure import FlopProxySampler, evaluate
    from partsim.nn import PositionPredictor, get_device
    from partsim.predictors import NNPredictor

    spec = DatasetSpec(n_history=4, horizon=10, n_trajectories=30, traj_len=70, seed=4)
    ds = make_dataset(spec)
    device = get_device()
    model = PositionPredictor(n_history=4, hidden=(16, 16))
    pred = NNPredictor(model, ds.scale, 4, device, name="nn-test")

    r = evaluate(pred, ds.windows, ds.targets, sampler=FlopProxySampler(), repeats=5)
    assert r.rmse >= 0.0
    assert r.latency_us > 0.0
    assert r.flops_per_pred > 0
    assert r.energy_proxy_j > 0.0


def test_fp16_energy_is_half_of_fp32():
    """The precision factor: 16-bit proxy energy is half the 32-bit value."""
    torch = pytest.importorskip("torch")
    from partsim.measure import FlopProxySampler

    s = FlopProxySampler()
    e32 = s.energy_joules(None, None, 1, 1000, 32, 1e-6)
    e16 = s.energy_joules(None, None, 1, 1000, 16, 1e-6)
    assert abs(e16 - e32 / 2) < 1e-30
