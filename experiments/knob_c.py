"""Knob C — architecture. Vary ONE thing: network STRUCTURE at matched cost.

Holds fixed: parameter/FLOP budget (roughly), input quality, precision, horizon,
dataset, training budget. Compares several shapes chosen to have *similar* FLOPs
but different depth/width, so the result isolates "structure matters" from "size
matters" (size is Knob A's job). Each shape is a point on accuracy-vs-energy;
because energy is ~matched, vertical spread is the architecture effect.

The printed table reports each shape's actual FLOPs so the near-match is
transparent (they are close, not identical).

Usage:
    python experiments/knob_c.py
    python experiments/knob_c.py --epochs 200 --seeds 0 1 2 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from partsim import viz
from partsim.nn import get_device
from partsim.sweep import make_fixed_datasets, print_points, run_config

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"

# (label, hidden) chosen for roughly-matched FLOPs (~2.5k-2.9k) at n_history=4.
SHAPES = [
    ("shallow-wide", (128,)),
    ("medium-2x32", (32, 32)),
    ("deep-3x24", (24, 24, 24)),
    ("deep-5x16", (16, 16, 16, 16, 16)),
]


def parse_args():
    p = argparse.ArgumentParser(description="Knob C: architecture comparison (matched FLOPs).")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--n-history", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Knob C (architecture) | device={device} | seeds={args.seeds} | epochs={args.epochs}")

    train_ds, eval_ds = make_fixed_datasets(args.n_history, args.horizon)

    points = []
    for label, hidden in SHAPES:
        pt = run_config(hidden, label, train_ds, eval_ds.windows, eval_ds.targets,
                        device=device, seeds=args.seeds, epochs=args.epochs,
                        n_history=args.n_history)
        points.append(pt)
        print(f"  done {label:<14s} flops={pt.flops:<6d} rmse={pt.rmse_mean:.3e} "
              f"+/- {pt.rmse_std:.1e}")

    print()
    print_points(points, xlabel="architecture")
    flops = [p.flops for p in points]
    print(f"\n  FLOP spread across shapes: {min(flops)}-{max(flops)} "
          f"({100*(max(flops)-min(flops))/min(flops):.0f}% range) -> roughly matched.")

    path = viz.plot_sweep_frontier(
        points, OUT_DIR / "knob_c_architecture.png",
        title="Knob C: architecture at matched FLOPs (shape vs accuracy)",
        annotate=True,
    )
    print(f"Saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
