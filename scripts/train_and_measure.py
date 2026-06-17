"""Checkpoint 3 entry point: train the NN predictor and measure all three ways.

Trains a small MLP to predict a particle's position `horizon` steps ahead from
its recent positions, then measures accuracy / latency / energy-proxy for three
predictors on held-out trajectories:

    1. exact-integration   (the physics, ground-truth method)
    2. nn-fp32             (the trained network)
    3. nn-fp16             (the same network at reduced precision -- "shrunk")

Outputs a metrics table plus two figures in outputs/.

Usage:
    python scripts/train_and_measure.py
    python scripts/train_and_measure.py --epochs 300 --horizon 20
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from partsim import viz
from partsim.measure import evaluate
from partsim.nn import (DatasetSpec, PositionPredictor, TrainConfig, get_device,
                        make_dataset, train)
from partsim.predictors import IntegratorPredictor, NNPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"


def parse_args():
    p = argparse.ArgumentParser(description="Train NN predictor + measure (checkpoint 3).")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--n-history", type=int, default=4)
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    spec = DatasetSpec(n_history=args.n_history, horizon=args.horizon, dt=args.dt, seed=0)
    train_ds = make_dataset(spec)
    eval_ds = make_dataset(DatasetSpec(n_history=args.n_history, horizon=args.horizon,
                                       dt=args.dt, seed=999, n_trajectories=200))
    print(f"Train samples: {len(train_ds.windows):,}  Eval samples: {len(eval_ds.windows):,}  "
          f"scale={train_ds.scale:.3f} m")

    # Seed weight initialization so this single-train demo is reproducible. (The
    # knob harness seeds per-config in sweep.train_model; this script trains once,
    # so without this the reported NN numbers would drift run-to-run.)
    import torch
    torch.manual_seed(0)
    model = PositionPredictor(n_history=args.n_history, hidden=tuple(args.hidden))
    print(f"Model: MLP {[2*args.n_history, *args.hidden, 2]}  "
          f"({sum(p.numel() for p in model.parameters()):,} params)")

    model, hist = train(model, train_ds, TrainConfig(epochs=args.epochs, device=str(device)))
    print(f"Final train loss {hist['train_loss'][-1]:.3e}  val loss {hist['val_loss'][-1]:.3e}")

    accel = (0.0, -9.81)
    predictors = [
        IntegratorPredictor(accel, args.dt, args.horizon, drag_coeff=spec.drag_coeff),
        NNPredictor(copy.deepcopy(model).float(), train_ds.scale, args.n_history, device,
                    name="nn-fp32", precision_bits=32),
        NNPredictor(copy.deepcopy(model), train_ds.scale, args.n_history, device,
                    name="nn-fp16", precision_bits=16),
    ]

    print("\nMeasurements (held-out trajectories):")
    results = []
    for pred in predictors:
        r = evaluate(pred, eval_ds.windows, eval_ds.targets)
        results.append(r)
        print("  " + r.as_row())

    print("\n  Note: energy is a FLOPs-based proxy, not measured wall-power "
          "(see measure.py).")

    if not args.no_save:
        c1 = viz.plot_training_curve(hist, OUT_DIR / "nn_training_curve.png")
        c2 = viz.plot_accuracy_energy(results, OUT_DIR / "accuracy_vs_energy.png")
        print(f"\nSaved {c1.relative_to(REPO_ROOT)} and {c2.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
