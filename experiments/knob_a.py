"""Knob A — model size. Vary ONE thing: the network's width / parameter count.

Holds fixed: input quality (clean), precision (fp32), depth pattern (one hidden
block of two equal layers), horizon, dataset, training budget. Sweeps width
across several sizes and plots the resulting accuracy-vs-energy frontier, with
the exact-integration method marked as the reference.

Usage:
    python experiments/knob_a.py
    python experiments/knob_a.py --epochs 200 --seeds 0 1 2 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from partsim import viz
from partsim.measure import evaluate
from partsim.nn import get_device
from partsim.predictors import IntegratorPredictor
from partsim.sweep import make_fixed_datasets, print_points, run_config

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"

SIZES = [(8,), (16, 16), (32, 32), (64, 64), (128, 128), (256, 256)]


def parse_args():
    p = argparse.ArgumentParser(description="Knob A: model size sweep.")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--n-history", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Knob A (model size) | device={device} | seeds={args.seeds} | epochs={args.epochs}")

    train_ds, eval_ds = make_fixed_datasets(args.n_history, args.horizon)

    points = []
    for hidden in SIZES:
        label = "x".join(str(h) for h in hidden)
        pt = run_config(hidden, label, train_ds, eval_ds.windows, eval_ds.targets,
                        device=device, seeds=args.seeds, epochs=args.epochs,
                        n_history=args.n_history)
        points.append(pt)
        print(f"  done {label:<10s} rmse={pt.rmse_mean:.3e} +/- {pt.rmse_std:.1e}  "
              f"E~{pt.energy_proxy_j:.2e} J")

    print()
    print_points(points, xlabel="width")

    # Exact-integration reference point (same drag model as the data).
    integ = IntegratorPredictor((0.0, -9.81), train_ds.spec.dt, args.horizon,
                                drag_coeff=train_ds.spec.drag_coeff)
    ref = evaluate(integ, eval_ds.windows, eval_ds.targets)
    print(f"\n  reference exact-integration: rmse={ref.rmse:.2e} m  E~{ref.energy_proxy_j:.2e} J")

    path = viz.plot_sweep_frontier(
        points, OUT_DIR / "knob_a_model_size.png",
        title="Knob A: accuracy vs energy as model size grows",
        baseline=("exact-integration", ref.energy_proxy_j, ref.rmse),
    )
    print(f"Saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
