"""Visualization: static trajectory plot, saved animation, optional live view.

All functions accept a `history` array of shape (T, N, 2) as produced by
`engine.Simulation.run()`. Saving uses Matplotlib's Pillow writer so no ffmpeg
is required. The live window is optional and guarded so headless runs still
produce committable artifacts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

# Default to a non-interactive backend; switch to interactive only for --live.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402


def _bounds(history, fallback):
    if fallback is not None:
        return fallback
    xmin, ymin = history.reshape(-1, 2).min(axis=0)
    xmax, ymax = history.reshape(-1, 2).max(axis=0)
    pad_x = 0.05 * (xmax - xmin + 1e-9)
    pad_y = 0.05 * (ymax - ymin + 1e-9)
    return (xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y)


def plot_trajectories(history: np.ndarray, save_path: str | Path, bounds=None, title=None):
    """Render every particle's full path to a PNG."""
    xmin, xmax, ymin, ymax = _bounds(history, bounds)
    fig, ax = plt.subplots(figsize=(8, 5))
    n = history.shape[1]
    for i in range(n):
        ax.plot(history[:, i, 0], history[:, i, 1], lw=1.2, alpha=0.8)
    ax.scatter(history[0, :, 0], history[0, :, 1], c="k", s=12, zorder=3, label="start")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title or "Particle trajectories (semi-implicit Euler)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def _make_animation(history, bounds, title, stride):
    xmin, xmax, ymin, ymax = _bounds(history, bounds)
    frames = range(0, history.shape[0], stride)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title or "Particle simulation")
    ax.grid(True, alpha=0.3)

    points = ax.scatter(history[0, :, 0], history[0, :, 1], s=25, c="tab:blue")
    trails = [ax.plot([], [], lw=0.8, alpha=0.4, c="tab:blue")[0] for _ in range(history.shape[1])]

    def update(k):
        points.set_offsets(history[k])
        for i, line in enumerate(trails):
            line.set_data(history[: k + 1, i, 0], history[: k + 1, i, 1])
        return [points, *trails]

    anim = FuncAnimation(fig, update, frames=frames, interval=30, blit=True)
    return fig, anim


def animate(history: np.ndarray, save_path: str | Path, bounds=None, title=None, stride=2, fps=30):
    """Save an animated GIF of the particle motion."""
    fig, anim = _make_animation(history, bounds, title, stride)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return save_path


def plot_benchmark(result, save_path: str | Path):
    """Two-panel benchmark figure from a `benchmark.SweepResult`.

    Left: wall-time vs particle count (log-log) per backend.
    Right: GPU speedup over the CPU baseline vs particle count.
    """
    ns = result.particle_counts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for name, times in result.times.items():
        ax1.plot(ns, [t * 1e3 for t in times], marker="o", label=name)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("particles (N)")
    ax1.set_ylabel(f"time for {result.n_steps} steps (ms)")
    ax1.set_title("Wall-time vs particle count")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    gpu = result.gpu_name()
    if gpu is not None:
        speed = result.speedup(gpu)
        ax2.plot(ns, speed, marker="o", color="tab:green", label=f"{gpu} vs {result.baseline}")
        ax2.axhline(1.0, ls="--", c="gray", alpha=0.7, label="parity (1x)")
        ax2.set_xscale("log")
        ax2.set_xlabel("particles (N)")
        ax2.set_ylabel("speedup (x)")
        ax2.set_title("GPU speedup over CPU baseline")
        ax2.grid(True, which="both", alpha=0.3)
        ax2.legend()
    else:
        ax2.text(0.5, 0.5, "no GPU backend available", ha="center", va="center")
        ax2.set_axis_off()

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def plot_training_curve(history: dict, save_path: str | Path):
    """Plot train/val loss vs epoch from a training-history dict."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="val")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss (normalized residual)")
    ax.set_title("NN predictor training")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def plot_accuracy_energy(results, save_path: str | Path, title=None):
    """Scatter of accuracy (RMSE) vs energy proxy for a list of MeasurementResult."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in results:
        ax.scatter(r.energy_proxy_j, r.rmse, s=80)
        ax.annotate(r.name, (r.energy_proxy_j, r.rmse),
                    textcoords="offset points", xytext=(8, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("energy per prediction (proxy, joules)")
    ax.set_ylabel("accuracy: RMSE vs ground truth (m)")
    ax.set_title(title or "Accuracy vs energy: three ways to predict")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def plot_sweep_frontier(points, save_path: str | Path, title=None, annotate=True,
                        baseline=None):
    """Accuracy (RMSE) vs energy proxy for a list of sweep.SweepPoint.

    Used for Knob A (model size) and Knob C (architecture). Error bars show the
    across-seed std of RMSE; energy is deterministic per config. An optional
    `baseline` (name, energy, rmse) marks the exact-integration reference.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))
    xs = [p.energy_proxy_j for p in points]
    ys = [p.rmse_mean for p in points]
    yerr = [p.rmse_std for p in points]
    ax.errorbar(xs, ys, yerr=yerr, fmt="o-", capsize=3, color="tab:blue", label="NN configs")
    if annotate:
        for p in points:
            ax.annotate(p.label, (p.energy_proxy_j, p.rmse_mean),
                        textcoords="offset points", xytext=(6, 5), fontsize=8)
    if baseline is not None:
        name, bx, by = baseline
        ax.scatter([bx], [by], marker="*", s=180, color="tab:green", zorder=5, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("energy per prediction (proxy, joules)")
    ax.set_ylabel("accuracy: RMSE vs ground truth (m)")
    ax.set_title(title or "Accuracy vs energy")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def plot_noise_curve(points, save_path: str | Path, title=None):
    """RMSE vs the swept independent variable (e.g. input noise sigma).

    Used for Knob B. Each point's `.x` is the independent variable; error bars
    are across-seed RMSE std. A twin annotation reminds that energy is constant.
    """
    xs = [p.x for p in points]
    ys = [p.rmse_mean for p in points]
    yerr = [p.rmse_std for p in points]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.errorbar(xs, ys, yerr=yerr, fmt="o-", capsize=3, color="tab:red")
    ax.set_yscale("log")
    ax.set_xlabel("input noise sigma (m of Gaussian sensor noise)")
    ax.set_ylabel("accuracy: RMSE vs ground truth (m)")
    ax.set_title(title or "Knob B: accuracy vs input quality (fixed model, fixed energy)")
    ax.grid(True, which="both", alpha=0.3)
    if points and points[0].energy_proxy_j:
        ax.text(0.97, 0.05,
                f"compute energy fixed at ~{points[0].energy_proxy_j:.1e} J/pred",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", alpha=0.7))
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return save_path


def show_live(history: np.ndarray, bounds=None, title=None, stride=2):
    """Open an interactive animated window. Requires a display.

    Falls back gracefully (returns False) if no interactive backend is usable.
    """
    try:
        matplotlib.use("MacOSX", force=True)
    except Exception:
        try:
            matplotlib.use("TkAgg", force=True)
        except Exception:
            return False
    import matplotlib.pyplot as _plt  # re-import under the new backend

    fig, anim = _make_animation(history, bounds, title, stride)
    _plt.show()
    # Keep a reference so the animation isn't garbage-collected before show().
    _ = anim
    return True
