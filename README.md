# Computational Efficiency: the energy cost of approximate intelligence

> **Thesis.** I built this because I'm genuinely concerned about how much energy we spend on
> computation — and how casually we spend it. The prevailing instinct is *bigger*: bigger
> models, more compute, scale until it works. But scale has a cost, and most of the time we're
> overpaying for it.
>
> This project measures that overpayment in a controlled setting. A neural network burned
> roughly **70× the energy of a closed-form equation** to predict the same motion — and did it
> *less accurately*. That's the core finding: **when the exact answer exists, learning it is
> pure waste.** And even when you genuinely need to approximate, there's a point where spending
> more energy stops buying you accuracy at all.
>
> Being efficient and mindful about how we structure these systems isn't optional anymore —
> it's the job. Measuring where the spending stops paying off, and refusing to overpay, is what
> a new standard for sustainable computing has to be built on.

## Overview

This project measures the three-way tradeoff between **accuracy**, **energy**, and
**latency** when predicting 2D particle motion, and shows how that tradeoff shifts as you
turn three "efficiency knobs."

A particle moves under gravity and quadratic air drag. We predict where it will be a fixed
horizon into the future **three ways**:

1. **Exact integration** — reconstruct velocity from the recent positions and step the
   physics forward. This is the ground-truth method (and the data generator).
2. **A small neural network** — an MLP trained to map recent positions → future position,
   a stand-in for the realistic case where you *don't* have the governing equations.
3. **The same network, shrunk / reduced-precision** — the "make it cheaper" lever.

For each predictor we report accuracy (RMSE vs the simulator), a FLOPs-based **energy proxy**,
and directly-measured **latency**. Then three controlled experiments each vary **one** thing
— model size, input quality, architecture — to trace one clean curve apiece.

The project is built **incrementally** as five independently runnable checkpoints, from a
pure-NumPy CPU simulator up to the full knob study.

## Quick start

```bash
pip install -e .            # core: numpy, matplotlib, pillow
pip install -e ".[dev]"     # + pytest
pip install -e ".[gpu]"     # + torch (needed from Checkpoint 2 on)
```

Run the pieces:

```bash
# Checkpoint 1 — CPU simulator + visuals
python scripts/run_cpu_sim.py
python scripts/run_cpu_sim.py --live          # interactive window (needs a display)

# Checkpoint 2 — CPU-vs-GPU benchmark
python scripts/bench_gpu.py

# Checkpoint 3 — train the NN + measure all three predictors
python scripts/train_and_measure.py

# Checkpoint 4 — the three knob experiments
python experiments/knob_a.py                  # model size
python experiments/knob_b.py                  # input quality (sensor noise)
python experiments/knob_c.py                  # architecture at matched FLOPs

# Tests
pytest -q
```

All scripts write figures to `outputs/`.

## Repo structure

```
src/partsim/
  config.py          # SimConfig: gravity, dt, drag, initial conditions, seed
  physics.py         # analytic closed-form ground truth (position/velocity of t)
  integrators.py     # semi-implicit (symplectic) Euler step
  engine.py          # Backend protocol + NumpyBackend + Simulation driver
  backends_torch.py  # TorchBackend (MPS/CUDA) — same Backend protocol
  benchmark.py       # CPU-vs-GPU sweep over particle count
  nn.py              # dataset + MLP predictor + training (best-checkpoint selection)
  predictors.py      # unified Predictor API: integrator / NN (fp32 / fp16)
  measure.py         # FLOP counting, latency timing, PowerSampler, evaluate()
  sweep.py           # multi-seed config harness shared by the knob experiments
  viz.py             # trajectory PNG, GIF, benchmark + frontier + noise charts
scripts/
  run_cpu_sim.py     # CP1 entry point
  bench_gpu.py       # CP2 benchmark
  train_and_measure.py  # CP3 train + measure
experiments/
  knob_a.py  knob_b.py  knob_c.py   # CP4 controlled studies
tests/
  test_physics.py  test_backends.py  test_predict_measure.py  test_sweep.py
outputs/             # generated figures (sample charts committed; bulk gitignored)
```

The `Backend` protocol in `engine.py` keeps the integration step rule independent of who
computes it: CP1 ships `NumpyBackend`, CP2 adds `TorchBackend`, and a future WebGPU compute
shader could implement the same interface without touching the driver.

---

# The five checkpoints

## Checkpoint 1 — CPU parametric simulator ✅

A vectorized 2D projectile simulator (NumPy), validated against the closed-form physics.

**The calculus connection.** Each particle's motion has an exact, continuous solution:

```
position(t) = x0 + v0·t + ½·a·t²
velocity(t) = v0 + a·t
```

The simulator does **not** use that formula. It advances motion by *numerical integration* —
stepping time forward in small increments `dt`:

```
v ← v + a·dt      (semi-implicit / symplectic Euler)
x ← x + v·dt
```

This is the discrete form of calculus integration; the closed form above is the `dt → 0`
limit. CP1 proves it by measuring the gap between the discrete integrator and the analytic
solution, and showing that gap shrink (roughly linearly — Euler is first-order) as `dt`
shrinks. Tests cover integrator-vs-analytic agreement, first-order convergence, and projectile
apex timing/symmetry.

## Checkpoint 2 — GPU-parallel sim + CPU-vs-GPU speedup ✅

Particle updates are **embarrassingly parallel**: every particle applies the same
`v += a·dt; x += v·dt` independently, so thousands update at once on a GPU. `TorchBackend`
implements the same `Backend` protocol as the NumPy one (drop-in interchangeable) and runs on
Metal/MPS here (CUDA elsewhere). A benchmark sweeps the particle count and times the loop on
each backend.

A *representative* run (Apple M4, 100 steps) — **absolute numbers vary with thermals and
load; treat them as illustrative, not a fixed quantity:**

| N | numpy-cpu | torch-mps | speedup |
|---|---|---|---|
| 1,000 | 0.4 ms | 3.8 ms | 0.11× |
| 10,000 | 2.9 ms | 4.0 ms | 0.73× |
| 100,000 | 27.1 ms | 11.0 ms | 2.5× |
| 1,000,000 | 345 ms | 129 ms | 2.7× |
| 4,000,000 | 1463 ms | 544 ms | 2.7× |

There's a **crossover**: at small N the GPU is *slower* (kernel-launch overhead dominates a
tiny workload); past ~100k particles it pulls clearly ahead. Parallel hardware only pays off
once the problem is big enough to saturate it. `outputs/gpu_speedup.png` plots wall-time vs N
(log-log) and the speedup curve. The **shape** of that curve — slow-then-crossover-then-plateau
— is the reproducible finding; the peak multiple itself drifts run to run (we've seen anywhere
from ~2.5× to ~4.5× on the same machine depending on thermal state and background load), which
is exactly why a GPU benchmark should be read as a trend, not a single number.

> **Fairness:** all backends use float32, state stays on-device through the loop (no per-step
> host↔device copies), GPU work is synchronized before the timer stops, and we report the
> best of several repeats after warmup. A torch-vs-numpy parity test guarantees identical
> trajectories.

## Checkpoint 3 — NN predictor + measurement harness ✅

The learned task: given a particle's `n_history` most recent positions, predict where it will
be `horizon` steps ahead. A small, physics-informed MLP (inputs made translation-relative, the
target a displacement) is trained against the simulator. The harness then scores **three
predictors** on held-out trajectories:

| method | what it does | RMSE vs truth | FLOPs/pred | energy (proxy) |
|---|---|---|---|---|
| `exact-integration` | reconstruct velocity, integrate the physics forward (with drag) | 2.1e-15 m (exact) | 144 | 1.4e-9 J |
| `nn-fp32` | one MLP forward pass | 9.0e-4 m | 9,730 | 9.7e-8 J |
| `nn-fp16` | same MLP at half precision | 9.3e-4 m | 9,730 | 4.9e-8 J |

(Seeded run — `train_and_measure.py` fixes the init seed, so these reproduce exactly; the
energy proxy and FLOP counts are deterministic regardless.) Produces
`outputs/nn_training_curve.png` and `outputs/accuracy_vs_energy.png`.

**The honest finding.** For this *known* physics, exact integration wins on every axis — both
more accurate **and** ~70× cheaper than the network. That's the point, stated plainly: a neural
net earns its keep only when you *lack* the governing equations or they're too expensive to
evaluate. What CP3 delivers is the **measuring apparatus** — and even here you can see the
energy cost of approximation, and that dropping to 16-bit roughly **halves** the energy proxy
for a small accuracy hit. CP4 turns that into controlled curves.

## Checkpoint 4 — three efficiency knobs ✅

Each experiment varies **one** thing and holds the rest fixed, runs across multiple seeds, and
reports RMSE mean ± std with the deterministic energy proxy. (On why the learned task uses air
drag, and how we know these results aren't artifacts of one drag value, see *Methodology*.)

### Knob A — model size (`experiments/knob_a.py`)

Width sweep, clean diminishing-returns frontier:

| width | params | energy (J) | RMSE (m) | ± |
|---|---|---|---|---|
| 8 | 90 | 1.8e-9 | 6.73e-3 | 1.2e-3 |
| 16×16 | 450 | 9.0e-9 | 2.91e-3 | 5.1e-4 |
| 32×32 | 1,410 | 2.8e-8 | 1.87e-3 | 3.0e-4 |
| 64×64 | 4,866 | 9.7e-8 | 1.07e-3 | 5.8e-5 |
| 128×128 | 17,922 | 3.6e-7 | 5.59e-4 | 2.8e-5 |
| 256×256 | 68,610 | 1.4e-6 | 4.94e-4 | 2.8e-5 |

Accuracy improves steeply, then plateaus: the last 4× of parameters (128×128 → 256×256) buys
~11%. More capacity costs more energy for ever-smaller accuracy gains.

### Knob B — input quality (`experiments/knob_b.py`)

Fixed 64×64 model; Gaussian sensor noise added to the **held-out** inputs only (trained on
clean data):

| σ (sensor noise) | RMSE (m) | ± |
|---|---|---|
| 0.0 | 1.07e-3 | 5.8e-5 |
| 0.001 | 8.66e-3 | 2.9e-4 |
| 0.005 | 4.29e-2 | 1.5e-3 |
| 0.01 | 8.56e-2 | 2.9e-3 |
| 0.05 | 4.08e-1 | 1.1e-2 |
| 0.1 | 7.47e-1 | 1.6e-2 |

Compute is **constant** (9,730 FLOPs) the whole way — accuracy degrades ~700× across the noise
range. The cost of bad input is pure accuracy loss you can't buy back with more compute.

### Knob C — architecture at matched FLOPs (`experiments/knob_c.py`)

Same compute budget (~2.5–2.9k FLOPs, 16% spread), different shapes:

| shape | params | RMSE (m) | ± |
|---|---|---|---|
| **shallow-wide** (128) | 1,410 | **6.88e-4** | 6.3e-5 |
| medium (32×32) | 1,410 | 1.87e-3 | 3.0e-4 |
| deep (24×24×24) | 1,466 | 2.65e-3 | 7.4e-4 |
| deep (16×16×16×16×16) | 1,266 | 2.23e-3 | 9.3e-4 |

At equal compute, **shallow-and-wide wins decisively** (≈3–4×), and the deeper nets also carry
the widest error bars. For this low-dimensional, mildly-nonlinear task, depth costs accuracy
and stability.

## Checkpoint 5 — this README

The full narrative tying it together: parametric motion → discrete integration → GPU
parallelism → learned approximation → the three-knob tradeoff — with the methodology and
honesty sections below.

---

## Methodology

### The bug that almost shipped

When I first ran the model-size experiment, the result was backwards — bigger models performed
*worse*, with huge error bars. Instead of accepting it or tuning until it looked right, I
stopped and instrumented the training: logging train loss, validation loss, and error per model
size, per seed.

The cause was subtle. My harness evaluated each model at its **final epoch** — but the bigger
models found their best solution partway through training and then drifted past it, overfitting.
By the final epoch they looked terrible, and how far each had drifted was random per seed, which
is what inflated the error bars. The small models never overfit, so they were unaffected.

The fix was to select each model's **best-validation checkpoint** instead of its final-epoch
weights — standard early-stopping-style model selection. That turned the curve into the clean
diminishing-returns frontier I expected and collapsed the error bars by 20–30×. I'm documenting
this because the broken version would have looked plausible enough to ship — and catching it was
the most important thing I did in this project.

### Why the learned task has air drag

Frictionless projectile motion is *affine* in the input
window — the future position is a linear function of the recent positions — so a plain linear
model solves it essentially exactly, and the model-size and architecture knobs become
meaningless (everything ties at the bottom). Adding quadratic drag (`a = g − c·|v|·v`) makes
the dynamics genuinely **nonlinear**, so capacity and architecture actually matter and a real
accuracy–energy frontier appears. Drag defaults to `0` in `SimConfig` (so the CP1 free-flight
analytic checks stay exact) and to `0.1` in the learning task's `DatasetSpec`.

### The knob results aren't an artifact of one drag value

A single-seed robustness check across drag ∈ {0.05, 0.1, 0.2} confirms both headline findings
hold (RMSE in meters):

| | drag 0.05 | drag 0.1 | drag 0.2 |
|---|---|---|---|
| **Knob A** (8 → 256×256) | monotone ↓ | monotone ↓ | monotone ↓ |
| **Knob C** best shape | shallow-wide | shallow-wide | shallow-wide |

The Knob A diminishing-returns frontier shows steep gains then a plateau at every drag (with
adjacent large models tying within single-seed noise *on the plateau* — which is what
"diminishing returns" means), and shallow-wide wins Knob C at all three drags by ≈2–4×.

---

## Limitations & honesty

A few things this project measures honestly, and a few it doesn't.

**The energy numbers are a proxy, not measured watts.** Energy here is computed from FLOPs and
latency, not read from a power meter on the chip. I built a `PowerSampler` hook so real
`powermetrics` wall-power could be plugged in later, but every energy figure in this README is
an estimate of compute cost, not measured joules.

**The fp16 energy savings are assumed, not measured.** fp16 and fp32 have the same FLOP count in
my accounting, so fp16's lower energy comes from an assumed precision factor (16/32). On real
hardware the actual savings depend on whether the workload is compute- or memory-bound and
whether dedicated fp16 units exist — so "fp16 is nearly free" is modeled, not proven.

**Of the three axes, latency is the only one measured directly.** Accuracy is real (against
ground truth) and latency is timed on-device, but energy is derived from those. The honest
ranking of confidence: accuracy and latency are hard data; energy is an informed estimate.

This entire project runs on a MacBook (Apple M4) — no datacenter GPU, no CUDA, no NVIDIA
tooling. The GPU work uses PyTorch's Metal (MPS) backend, and because the M4 exposes no NVML
power interface, energy is the FLOPs-based proxy described above rather than measured wall-power.
None of this affects correctness: the physics, the training, and the accuracy results are
hardware-independent and reproduce bit-for-bit (CP1, CP4) on any machine. The constraint shaped
the tooling choices, not the validity of the results — and it means the whole project is
reproducible on a laptop, not a cluster.
