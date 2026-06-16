"""Measurement harness: accuracy, latency, and an energy proxy per prediction.

The project's claim is that approximate prediction has a *measurable* cost. This
module is where the measuring happens. For any predictor it reports:

  * **accuracy** — RMSE of predicted position vs the ground-truth simulator
    position, in meters.
  * **latency** — wall-time per prediction, timed on the predictor's native
    device with warmup and synchronization, amortized over a batch.
  * **energy (proxy)** — see the honesty note below.

--------------------------------------------------------------------------------
ENERGY IS A PROXY — read this.
--------------------------------------------------------------------------------
This project was developed on an Apple M4, which has no NVIDIA GPU, so NVML /
nvidia-smi power readings are unavailable. We therefore estimate energy with a
transparent model rather than measuring wall-power:

    energy_per_prediction ~= FLOPs x JOULES_PER_FLOP x (precision_bits / 32)

The FLOP count is exact (analytic). `JOULES_PER_FLOP` is an order-of-magnitude
constant for arithmetic energy on modern hardware; the precision factor reflects
that lower-precision ops cost roughly proportionally less. This is a *model*,
not a measurement — its absolute scale is uncertain, but it is consistent across
predictors, so the *relative* comparisons (and the knob curves in CP4) are
meaningful. Latency is reported separately as a second, directly-measured cost
axis.

The `PowerSampler` interface below is designed so a real sampler (e.g. macOS
`powermetrics`, which needs sudo) can drop in later and replace the proxy with
measured joules, without changing any caller.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np

# Order-of-magnitude arithmetic energy. ~10 pJ/FLOP is a commonly cited figure
# for general-purpose hardware; treat the absolute value as uncertain.
JOULES_PER_FLOP = 1e-11


def mlp_flops(model, n_history: int) -> int:
    """Analytic forward-pass FLOPs for a PositionPredictor-style MLP.

    Counts a multiply-add as 2 FLOPs for each Linear weight, plus bias adds, plus
    one FLOP per ReLU element. Independent of batch size (per single prediction).
    """
    import torch.nn as nn

    flops = 0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            in_f, out_f = m.in_features, m.out_features
            flops += 2 * in_f * out_f          # multiply-adds
            if m.bias is not None:
                flops += out_f                  # bias adds
        elif isinstance(m, nn.ReLU):
            pass  # added below per-activation; handled via linear outputs
    # ReLU activations: one comparison per output of each non-final Linear.
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    for m in linears[:-1]:
        flops += m.out_features
    return int(flops)


@dataclass
class MeasurementResult:
    name: str
    rmse: float                 # meters
    latency_us: float           # microseconds per prediction
    flops_per_pred: int
    precision_bits: int
    energy_proxy_j: float       # joules per prediction (proxy)
    real_energy_j: Optional[float] = None  # filled if a real PowerSampler is used
    device: str = "cpu"

    def as_row(self) -> str:
        e = f"{self.energy_proxy_j:.2e}"
        return (f"{self.name:<20s} rmse={self.rmse:.4e} m  "
                f"lat={self.latency_us:8.2f} us  flops={self.flops_per_pred:>7d}  "
                f"E~{e} J ({self.precision_bits}-bit)")


# --------------------------------------------------------------------------- #
# Power sampling: proxy now, real measurement later (same interface).
# --------------------------------------------------------------------------- #
class PowerSampler(Protocol):
    name: str

    def energy_joules(
        self,
        run_once: Callable[[], object],
        sync: Callable[[], None],
        n_calls: int,
        flops_per_pred: int,
        precision_bits: int,
        latency_s: float,
    ) -> Optional[float]:
        """Energy per prediction in joules, or None if not measurable here."""
        ...


class FlopProxySampler:
    """Estimate energy from FLOPs and precision (the default, documented proxy)."""

    name = "flop-proxy"

    def __init__(self, joules_per_flop: float = JOULES_PER_FLOP):
        self.joules_per_flop = joules_per_flop

    def energy_joules(self, run_once, sync, n_calls, flops_per_pred, precision_bits, latency_s):
        return flops_per_pred * self.joules_per_flop * (precision_bits / 32.0)


class NullPowerSampler:
    """Reports no energy (placeholder when neither proxy nor hardware is used)."""

    name = "null"

    def energy_joules(self, *args, **kwargs):
        return None


def measure_latency(predictor, windows, repeats: int = 20, warmup: int = 3) -> float:
    """Best per-prediction latency in seconds, over `repeats` runs after warmup."""
    run_once, sync, batch = predictor.timed_call(windows)
    for _ in range(warmup):
        run_once()
        sync()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_once()
        sync()
        best = min(best, time.perf_counter() - t0)
    return best / batch


def evaluate(
    predictor,
    windows: np.ndarray,
    ground_truth: np.ndarray,
    sampler: PowerSampler | None = None,
    repeats: int = 20,
) -> MeasurementResult:
    """Measure accuracy, latency, and energy for one predictor."""
    sampler = sampler if sampler is not None else FlopProxySampler()

    pred = predictor.predict(windows)
    rmse = float(np.sqrt(((pred - ground_truth) ** 2).sum(axis=1).mean()))

    latency_s = measure_latency(predictor, windows, repeats=repeats)
    run_once, sync, batch = predictor.timed_call(windows)
    real = sampler.energy_joules(
        run_once, sync, batch, predictor.flops_per_prediction,
        predictor.precision_bits, latency_s,
    )

    proxy = FlopProxySampler().energy_joules(
        run_once, sync, batch, predictor.flops_per_prediction,
        predictor.precision_bits, latency_s,
    )

    device = getattr(getattr(predictor, "device", None), "type", "cpu")
    return MeasurementResult(
        name=predictor.name,
        rmse=rmse,
        latency_us=latency_s * 1e6,
        flops_per_pred=predictor.flops_per_prediction,
        precision_bits=predictor.precision_bits,
        energy_proxy_j=proxy,
        real_energy_j=real if (sampler.name not in ("flop-proxy", "null")) else None,
        device=str(device),
    )
