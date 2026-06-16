"""Reusable harness for the checkpoint-4 knob experiments.

Each knob varies ONE thing and holds the rest fixed. This module provides the
shared machinery so the three experiment scripts stay thin and identical in
methodology:

  * a fixed train / eval dataset (generated once, reused across configs),
  * `run_config(...)` which trains a given architecture across several random
    seeds and returns aggregated accuracy (mean +/- std) plus the deterministic
    energy/FLOP numbers,
  * optional input-noise injection (for the input-quality knob) and reduced
    precision (so the same harness can express quantization).

Energy is the documented FLOPs-based proxy from `measure.py` (no NVML here).
Accuracy is RMSE vs the ground-truth simulator on held-out trajectories.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .measure import evaluate
from .nn import Dataset, DatasetSpec, PositionPredictor, TrainConfig, get_device, make_dataset, train
from .predictors import NNPredictor


@dataclass
class SweepPoint:
    label: str
    flops: int
    energy_proxy_j: float
    rmse_mean: float
    rmse_std: float
    latency_us_mean: float
    n_params: int
    precision_bits: int = 32
    x: Optional[float] = None       # generic independent variable (e.g. noise sigma)
    extra: dict = field(default_factory=dict)


def make_fixed_datasets(n_history: int, horizon: int, dt: float = 0.01, drag_coeff: float = 0.1):
    """Train and eval datasets, generated once and shared across all configs."""
    train_ds = make_dataset(
        DatasetSpec(n_history=n_history, horizon=horizon, dt=dt, drag_coeff=drag_coeff, seed=0)
    )
    eval_ds = make_dataset(
        DatasetSpec(n_history=n_history, horizon=horizon, dt=dt, drag_coeff=drag_coeff,
                    seed=999, n_trajectories=200)
    )
    return train_ds, eval_ds


def train_model(hidden, train_ds: Dataset, device, seed: int, epochs: int, n_history: int):
    import torch

    torch.manual_seed(seed)
    model = PositionPredictor(n_history=n_history, hidden=tuple(hidden))
    model, _ = train(model, train_ds, TrainConfig(epochs=epochs, seed=seed, device=str(device)))
    return model


def _apply_noise(windows: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma <= 0:
        return windows
    rng = np.random.default_rng(seed)
    return windows + rng.normal(0.0, sigma, size=windows.shape)


def run_config(
    hidden,
    label: str,
    train_ds: Dataset,
    eval_windows: np.ndarray,
    eval_targets: np.ndarray,
    *,
    device=None,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 150,
    n_history: int = 4,
    precision_bits: int = 32,
    noise_sigma: float = 0.0,
    x: Optional[float] = None,
    repeats: int = 10,
) -> SweepPoint:
    """Train `hidden` across `seeds` and aggregate accuracy; energy is fixed.

    For the input-quality knob, `noise_sigma > 0` adds Gaussian sensor noise to
    the (held-out) evaluation windows — the model is still trained on clean data.
    """
    device = device or get_device()
    rmses, lats = [], []
    flops = energy = n_params = None

    for seed in seeds:
        model = train_model(hidden, train_ds, device, seed, epochs, n_history)
        n_params = sum(p.numel() for p in model.parameters())
        m = copy.deepcopy(model)
        pred = NNPredictor(m, train_ds.scale, n_history, device,
                           name=label, precision_bits=precision_bits)
        windows = _apply_noise(eval_windows, noise_sigma, seed=1000 + seed)
        r = evaluate(pred, windows, eval_targets, repeats=repeats)
        rmses.append(r.rmse)
        lats.append(r.latency_us)
        flops, energy = r.flops_per_pred, r.energy_proxy_j

    return SweepPoint(
        label=label,
        flops=int(flops),
        energy_proxy_j=float(energy),
        rmse_mean=float(np.mean(rmses)),
        rmse_std=float(np.std(rmses)),
        latency_us_mean=float(np.mean(lats)),
        n_params=int(n_params),
        precision_bits=precision_bits,
        x=x,
    )


def print_points(points: Sequence[SweepPoint], xlabel: str = "config"):
    print(f"  {xlabel:<16s} {'params':>8s} {'flops':>8s} {'energy(J)':>11s} "
          f"{'rmse(m)':>12s} {'+/-':>10s}")
    print("  " + "-" * 70)
    for p in points:
        print(f"  {p.label:<16s} {p.n_params:>8d} {p.flops:>8d} "
              f"{p.energy_proxy_j:>11.2e} {p.rmse_mean:>12.4e} {p.rmse_std:>10.2e}")
