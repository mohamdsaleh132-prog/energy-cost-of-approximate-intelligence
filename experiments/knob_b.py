"""Knob B — input quality. Vary ONE thing: Gaussian sensor noise on the input.

Holds fixed: the model (a single fp32 architecture, trained once on CLEAN data),
precision, horizon, dataset, training budget, and therefore the compute energy
per prediction. Sweeps the noise level added to the held-out evaluation windows
and measures how accuracy degrades.

The point: a cheaper / dirtier input is its own efficiency lever. Here compute
energy is constant, so the accuracy-vs-energy point slides straight up as the
input gets noisier — you pay for input quality somewhere other than FLOPs.

Usage:
    python experiments/knob_b.py
    python experiments/knob_b.py --hidden 64 64 --epochs 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

from partsim import viz
from partsim.nn import get_device
from partsim.sweep import make_fixed_datasets, print_points, run_config

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"

# meters of Gaussian sensor noise added to each observed position
NOISE_SIGMAS = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1]


def parse_args():
    p = argparse.ArgumentParser(description="Knob B: input-quality sweep.")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--n-history", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    hidden = tuple(args.hidden)
    print(f"Knob B (input quality) | device={device} | model={hidden} | "
          f"seeds={args.seeds} | epochs={args.epochs}")

    train_ds, eval_ds = make_fixed_datasets(args.n_history, args.horizon)

    points = []
    for sigma in NOISE_SIGMAS:
        label = f"sigma={sigma}"
        pt = run_config(hidden, label, train_ds, eval_ds.windows, eval_ds.targets,
                        device=device, seeds=args.seeds, epochs=args.epochs,
                        n_history=args.n_history, noise_sigma=sigma, x=sigma)
        points.append(pt)
        print(f"  done {label:<12s} rmse={pt.rmse_mean:.3e} +/- {pt.rmse_std:.1e}")

    print()
    print_points(points, xlabel="noise")

    path = viz.plot_noise_curve(
        points, OUT_DIR / "knob_b_input_quality.png",
        title="Knob B: accuracy vs input noise (fixed model, fixed compute energy)",
    )
    print(f"Saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
