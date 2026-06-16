"""Checkpoint 1 entry point: run the CPU particle simulation and visualize it.

Runs a seeded projectile simulation, reports how closely the discrete
integrator tracks the analytic closed form (the calculus connection), and
writes a trajectory PNG and an animated GIF to `outputs/`. Pass `--live` for an
interactive window.

Usage:
    python scripts/run_cpu_sim.py
    python scripts/run_cpu_sim.py --live
    python scripts/run_cpu_sim.py --bounce --particles 30 --steps 400
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from partsim import SimConfig, Simulation
from partsim.physics import analytic_trajectory
from partsim import viz

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"


def parse_args():
    p = argparse.ArgumentParser(description="CPU particle simulation (checkpoint 1).")
    p.add_argument("--particles", type=int, default=12)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bounce", action="store_true", help="enable floor bounce (livelier demo)")
    p.add_argument("--live", action="store_true", help="open an interactive animated window")
    p.add_argument("--no-save", action="store_true", help="skip writing PNG/GIF artifacts")
    return p.parse_args()


def report_accuracy(history, config):
    """Compare the integrator to the analytic closed form (free flight only)."""
    pos0, vel0 = config.sample_initial_state()
    exact = analytic_trajectory(pos0, vel0, config.accel, config.dt, config.n_steps)
    err = np.linalg.norm(history - exact, axis=2)  # (T, N) per-particle distance
    max_err = err.max()
    final_err = err[-1].mean()
    print(f"  integrator vs analytic closed form (free flight):")
    print(f"    max position error over run : {max_err:.4e} m")
    print(f"    mean final-step error        : {final_err:.4e} m")
    print(f"    (semi-implicit Euler; error shrinks ~linearly as dt -> 0)")


def main():
    args = parse_args()
    config = SimConfig(
        n_particles=args.particles,
        n_steps=args.steps,
        dt=args.dt,
        seed=args.seed,
        floor_bounce=args.bounce,
    )

    sim = Simulation(config)
    history = sim.run()

    print(f"Ran {config.n_particles} particles for {config.n_steps} steps "
          f"(dt={config.dt}, t={config.n_steps * config.dt:.2f}s) on backend "
          f"'{sim.backend.name}'.")
    if not config.floor_bounce:
        report_accuracy(history, config)
    else:
        print("  floor bounce enabled -> skipping analytic comparison (non-free-flight).")

    if not args.no_save:
        png = viz.plot_trajectories(history, OUT_DIR / "trajectories.png", bounds=config.bounds)
        gif = viz.animate(history, OUT_DIR / "sim.gif", bounds=config.bounds)
        print(f"Saved {png.relative_to(REPO_ROOT)} and {gif.relative_to(REPO_ROOT)}")

    if args.live:
        ok = viz.show_live(history, bounds=config.bounds)
        if not ok:
            print("Live view unavailable (no interactive display backend).")


if __name__ == "__main__":
    main()
