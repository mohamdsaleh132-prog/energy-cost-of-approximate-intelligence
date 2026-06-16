# Computational Efficiency: the energy cost of approximate intelligence

> **Thesis:** Approximate intelligence has a measurable energy cost. This project
> measures the tradeoff between **accuracy**, **energy**, and **latency** when you predict
> 2D particle motion three different ways — and shows how that tradeoff shifts when you turn
> three different "efficiency knobs."

This is a portfolio project built **incrementally**, one runnable checkpoint at a time. The
full narrative (parametric motion → discrete integration → GPU parallelism → learned
approximation → the three-knob tradeoff) lands in the final checkpoint. Right now we are at:

## Checkpoint 1 — CPU parametric particle simulator ✅

A vectorized 2D projectile simulator (NumPy), validated against the closed-form physics.

**The calculus connection.** Each particle's motion has an exact, continuous solution:

```
position(t) = x0 + v0·t + ½·a·t²
velocity(t) = v0 + a·t
```

The simulator does **not** use that formula. Instead it advances motion by *numerical
integration* — stepping time forward in small increments `dt`:

```
v ← v + a·dt      (semi-implicit / symplectic Euler)
x ← x + v·dt
```

This is the discrete version of calculus integration. The closed form above is what you get
as `dt → 0`. Checkpoint 1 proves this: it measures the gap between the discrete integrator
and the analytic solution, and shows that gap shrink (roughly linearly — Euler is
first-order) as `dt` shrinks.

### Install

```bash
pip install -e .            # installs numpy, matplotlib, pillow
pip install -e ".[dev]"     # also installs pytest
```

### Run

```bash
python scripts/run_cpu_sim.py            # prints accuracy summary; writes outputs/
python scripts/run_cpu_sim.py --live     # interactive animated window (needs a display)
python scripts/run_cpu_sim.py --bounce --particles 30 --steps 400   # livelier demo
```

You should see:
- a printed **max position error vs the analytic closed form** (small, and smaller for
  smaller `dt`),
- `outputs/trajectories.png` — a fan of parabolic arcs,
- `outputs/sim.gif` — the particles in motion.

### Test

```bash
pytest -q
```

Tests cover: integrator-vs-analytic agreement, error decreasing as `dt` halves
(≈ first-order convergence), and projectile apex timing/symmetry.

### Layout

```
src/partsim/
  config.py       # SimConfig: gravity, dt, initial conditions, seed
  physics.py      # analytic closed-form ground truth
  integrators.py  # semi-implicit Euler step (the discrete integrator)
  engine.py       # Backend protocol + NumpyBackend + Simulation driver
  viz.py          # trajectory PNG, animated GIF, optional live window
scripts/run_cpu_sim.py
tests/test_physics.py
```

The `Backend` protocol in `engine.py` keeps the step rule independent of who computes it, so
the next checkpoint can drop in a GPU (PyTorch/MPS) backend — and eventually a WebGPU compute
shader — without changing the driver.

## Roadmap

2. GPU-parallel sim (PyTorch/MPS) + CPU-vs-GPU speedup benchmark.
3. A neural-net position predictor + the accuracy/energy/latency measurement harness.
4. Three controlled "efficiency knob" experiments (model size, input quality, architecture).
5. Full README narrative, honest about measurement limitations.

> **Note on hardware:** this project was developed on an Apple M4 (no NVIDIA GPU). The GPU
> path uses PyTorch's Metal (MPS) backend, and since NVML/nvidia-smi power readings are
> unavailable, energy is measured with a **FLOPs × latency proxy** (documented as a proxy,
> not wall-power) with a pluggable interface for real power sampling later.
