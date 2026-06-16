"""Checkpoint 4 tests: the knob-sweep harness behaves sanely.

Kept fast with tiny models / few epochs. Torch-dependent, so skips cleanly if
torch isn't installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from partsim.nn import get_device
from partsim.sweep import SweepPoint, make_fixed_datasets, run_config


def _small_datasets():
    # small + short horizon keeps the test quick
    return make_fixed_datasets(n_history=3, horizon=6)


def test_run_config_returns_aggregated_point():
    train_ds, eval_ds = _small_datasets()
    pt = run_config((8,), "tiny", train_ds, eval_ds.windows, eval_ds.targets,
                    device=get_device(), seeds=(0, 1), epochs=5, n_history=3, repeats=3)
    assert isinstance(pt, SweepPoint)
    assert pt.rmse_mean > 0 and pt.rmse_std >= 0
    assert pt.flops > 0 and pt.energy_proxy_j > 0
    assert pt.n_params > 0


def test_bigger_model_has_more_flops():
    train_ds, eval_ds = _small_datasets()
    small = run_config((8,), "s", train_ds, eval_ds.windows, eval_ds.targets,
                       device=get_device(), seeds=(0,), epochs=3, n_history=3)
    big = run_config((64, 64), "b", train_ds, eval_ds.windows, eval_ds.targets,
                     device=get_device(), seeds=(0,), epochs=3, n_history=3)
    assert big.flops > small.flops
    assert big.energy_proxy_j > small.energy_proxy_j


def test_input_noise_degrades_accuracy():
    """Knob B premise: heavy input noise should worsen RMSE vs the clean case."""
    train_ds, eval_ds = _small_datasets()
    clean = run_config((32, 32), "clean", train_ds, eval_ds.windows, eval_ds.targets,
                       device=get_device(), seeds=(0, 1), epochs=40, n_history=3,
                       noise_sigma=0.0)
    noisy = run_config((32, 32), "noisy", train_ds, eval_ds.windows, eval_ds.targets,
                       device=get_device(), seeds=(0, 1), epochs=40, n_history=3,
                       noise_sigma=0.1)
    assert noisy.rmse_mean > clean.rmse_mean
