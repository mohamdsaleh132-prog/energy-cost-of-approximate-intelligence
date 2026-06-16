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

## Checkpoint 2 — GPU-parallel sim + CPU-vs-GPU speedup ✅

Particle updates are **embarrassingly parallel**: every particle applies the same
`v += a·dt; x += v·dt` independently, so thousands of them can update at once on a GPU. This
checkpoint adds a PyTorch backend (`TorchBackend`) that implements the *same* `Backend`
protocol as the NumPy one — drop-in interchangeable — and runs on the GPU (Metal/MPS here,
CUDA elsewhere). A benchmark sweeps the particle count and times the integration loop on each
backend.

### Run

```bash
pip install -e ".[gpu]"     # adds torch
python scripts/bench_gpu.py
python scripts/bench_gpu.py --steps 200 --repeats 5
```

### What it shows

There's a **crossover**: at small N the GPU is *slower* — kernel-launch overhead dominates a
tiny workload — but as N grows it pulls ahead. On the dev machine (Apple M4, 100 steps):

| N | numpy-cpu | torch-mps | speedup |
|---|---|---|---|
| 1,000 | 0.8 ms | 4.5 ms | 0.18× |
| 10,000 | 5.6 ms | 8.7 ms | 0.65× |
| 100,000 | 54.6 ms | 13.3 ms | 4.1× |
| 1,000,000 | 803 ms | 276 ms | 2.9× |
| 4,000,000 | 3116 ms | 881 ms | 3.5× |

`outputs/gpu_speedup.png` plots wall-time vs N (log-log) and the GPU speedup curve. The
takeaway: parallel hardware only pays off once the problem is big enough to saturate it —
the hardware-efficiency story made concrete. (Numbers vary by machine and thermals; the
benchmark also reports `torch-cpu` to separate framework overhead from the GPU effect.)

> **Fairness:** all backends use float32, state stays on-device through the loop (no per-step
> host↔device copies), GPU work is synchronized before the timer stops, and we report the
> best of several repeats after warmup. A torch-vs-numpy parity test guarantees the GPU
> computes the same trajectory as the CPU baseline.

## Checkpoint 3 — NN predictor + measurement harness ✅

The learned task: given a particle's `n_history` most recent positions, predict where it will
be `horizon` steps ahead. A small MLP (physics-informed: inputs are made translation-relative,
the target is a displacement) is trained against the simulator. Then a measurement harness
scores **three ways to predict** on held-out trajectories:

| method | what it does | RMSE vs truth | FLOPs/pred | energy (proxy) |
|---|---|---|---|---|
| `exact-integration` | reconstruct velocity, integrate the physics forward | ~1e-15 m (exact) | 84 | 8.4e-10 J |
| `nn-fp32` | one MLP forward pass | ~2.6e-4 m | 9,730 | 9.7e-8 J |
| `nn-fp16` | same MLP at half precision | ~3.7e-4 m | 9,730 | 4.9e-8 J |

(Numbers from the dev machine; yours will vary slightly.)

### Run

```bash
python scripts/train_and_measure.py
python scripts/train_and_measure.py --epochs 300 --horizon 20 --hidden 128 128
```

Produces `outputs/nn_training_curve.png` and `outputs/accuracy_vs_energy.png`.

### The honest finding

For this *known, trivial* physics, exact integration wins on every axis — it's both more
accurate **and** ~100× cheaper than the network. That's the point, stated honestly: a neural
net is a stand-in for situations where you *don't* have the governing equations (or they're
too expensive to evaluate). What this checkpoint establishes is the **measuring apparatus** —
and even here you can already see the energy cost of approximation, and that dropping the
network to 16-bit roughly **halves** its energy proxy for a small accuracy hit. Checkpoint 4
turns that into controlled curves.

### Energy is a proxy — and we say so

No NVIDIA GPU here means no NVML power readings. Energy is estimated as
`FLOPs × JOULES_PER_FLOP × (precision_bits/32)` — exact FLOP counts, an order-of-magnitude
energy-per-FLOP constant, and a precision factor. It's a *model*, not a wall-power
measurement; absolute scale is uncertain but it's consistent across predictors, so relative
comparisons hold. The `PowerSampler` interface in `measure.py` is built so a real sampler
(e.g. macOS `powermetrics`, sudo) can replace the proxy later without changing callers.
Latency is reported separately as a directly-measured second cost axis.

New modules: `nn.py` (dataset + model + training), `predictors.py` (unified `Predictor` API
for the three methods), `measure.py` (FLOP counting, latency timing, `PowerSampler`,
`evaluate`).

## Roadmap

4. Three controlled "efficiency knob" experiments (model size, input quality, architecture).
5. Full README narrative, honest about measurement limitations.

> **Note on hardware:** this project was developed on an Apple M4 (no NVIDIA GPU). The GPU
> path uses PyTorch's Metal (MPS) backend, and since NVML/nvidia-smi power readings are
> unavailable, energy is measured with a **FLOPs × latency proxy** (documented as a proxy,
> not wall-power) with a pluggable interface for real power sampling later.
