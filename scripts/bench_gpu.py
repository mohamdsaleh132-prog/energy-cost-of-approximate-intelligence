"""Checkpoint 2 entry point: CPU-vs-GPU particle-update benchmark.

Sweeps the particle count, times the integration loop on each available backend
(NumPy CPU, Torch CPU, Torch GPU/MPS), prints a table, and writes a speedup
chart to `outputs/gpu_speedup.png`.

Usage:
    python scripts/bench_gpu.py
    python scripts/bench_gpu.py --steps 200 --repeats 5
    python scripts/bench_gpu.py --counts 1000 10000 100000 1000000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from partsim import benchmark, viz

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"


def parse_args():
    p = argparse.ArgumentParser(description="CPU-vs-GPU benchmark (checkpoint 2).")
    p.add_argument("--steps", type=int, default=benchmark.DEFAULT_N_STEPS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--counts", type=int, nargs="+", default=list(benchmark.DEFAULT_PARTICLE_COUNTS))
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def print_table(result):
    names = list(result.times.keys())
    header = "  N".ljust(12) + "".join(f"{n:>14s}" for n in names)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for i, n in enumerate(result.particle_counts):
        row = f"  {n:<10,d}"
        for name in names:
            row += f"{result.times[name][i] * 1e3:>13.2f}m"  # ms
        print(row)

    gpu = result.gpu_name()
    if gpu is not None:
        print(f"\n  Speedup ({gpu} vs {result.baseline}):")
        for n, s in zip(result.particle_counts, result.speedup(gpu)):
            print(f"    N={n:>10,d} : {s:6.2f}x")
        best = max(result.speedup(gpu))
        print(f"\n  Peak GPU speedup: {best:.1f}x")


def main():
    args = parse_args()
    backends = benchmark.available_backends()
    print("Backends:", ", ".join(b.name for b in backends))
    if all(not b.name.startswith("torch") or b.device.type == "cpu" for b in backends):
        print("WARNING: no GPU backend detected — speedup panel will be empty.")
    print(f"Timing {args.steps} integration steps per run, best of {args.repeats} repeats.\n")

    result = benchmark.run_sweep(
        particle_counts=args.counts, n_steps=args.steps, repeats=args.repeats, progress=False
    )
    print_table(result)

    if not args.no_save:
        path = viz.plot_benchmark(result, OUT_DIR / "gpu_speedup.png")
        print(f"\nSaved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
