"""Neural-network position predictor and its training data.

The learned task: given a particle's `n_history` most recent positions, predict
where it will be `horizon` steps in the future. This is the "approximate
intelligence" alternative to running the physics forward by integration.

Two physics-informed choices make the problem well conditioned and the model
small:

  * **Translation invariance.** Motion doesn't depend on absolute location, so
    we express each window *relative to its last observed position* (the last
    point becomes the origin). The model never sees absolute coordinates.
  * **Residual target.** The model predicts the *displacement* from the last
    observed position to the future position, not the absolute future position.

A scale factor (estimated from the training set) normalizes displacements to
~unit magnitude so a plain MLP trains quickly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .config import SimConfig
from .engine import Simulation


@dataclass
class DatasetSpec:
    n_history: int = 4          # how many past positions the model sees
    horizon: int = 10           # how many steps ahead to predict
    n_trajectories: int = 400   # distinct simulated particles
    traj_len: int = 120         # steps per trajectory
    dt: float = 0.01
    # Quadratic air drag makes the dynamics nonlinear, so model capacity and
    # architecture actually matter (frictionless motion is affine in the input
    # window and a linear model solves it exactly). 0.0 recovers free flight;
    # 0.1 is a strong-drag regime that yields a clean accuracy-energy frontier.
    drag_coeff: float = 0.1
    seed: int = 0


def _simulate_trajectories(spec: DatasetSpec) -> np.ndarray:
    """Return positions of shape (n_trajectories, traj_len+1, 2)."""
    cfg = SimConfig(
        n_particles=spec.n_trajectories,
        n_steps=spec.traj_len,
        dt=spec.dt,
        seed=spec.seed,
        drag_coeff=spec.drag_coeff,
        # a wide spread of launches so the model sees varied motion
        speed_range=(5.0, 18.0),
        angle_range_deg=(10.0, 90.0),
        floor_bounce=False,
    )
    history = Simulation(cfg).run()           # (traj_len+1, N, 2)
    return np.transpose(history, (1, 0, 2))   # (N, traj_len+1, 2)


@dataclass
class Dataset:
    """Windowed samples plus the bookkeeping needed to predict in real units."""

    windows: np.ndarray      # (M, n_history, 2) absolute past positions
    targets: np.ndarray      # (M, 2) absolute future position
    spec: DatasetSpec
    scale: float             # displacement normalization constant (meters)

    def relative_inputs(self) -> np.ndarray:
        """Windows expressed relative to their last point, flattened+scaled."""
        rel = (self.windows - self.windows[:, -1:, :]) / self.scale
        return rel.reshape(len(self.windows), -1).astype(np.float32)

    def relative_targets(self) -> np.ndarray:
        """Target displacement from the last observed point, scaled."""
        disp = (self.targets - self.windows[:, -1, :]) / self.scale
        return disp.astype(np.float32)


def make_dataset(spec: DatasetSpec | None = None) -> Dataset:
    spec = spec or DatasetSpec()
    traj = _simulate_trajectories(spec)
    n_traj, T, _ = traj.shape

    windows, targets = [], []
    last = T - spec.horizon  # last window-start index with a valid target
    for i in range(0, last - spec.n_history + 1):
        w = traj[:, i : i + spec.n_history, :]              # (N, n_history, 2)
        t = traj[:, i + spec.n_history - 1 + spec.horizon]  # (N, 2)
        windows.append(w)
        targets.append(t)

    windows = np.concatenate(windows, axis=0)
    targets = np.concatenate(targets, axis=0)

    disp = targets - windows[:, -1, :]
    scale = float(np.sqrt((disp**2).sum(axis=1)).mean()) + 1e-8
    return Dataset(windows=windows, targets=targets, spec=spec, scale=scale)


class PositionPredictor(nn.Module):
    """A small MLP: relative position history -> relative future displacement.

    `hidden` is a tuple of layer widths; an empty tuple makes a linear model.
    The architecture is intentionally configurable so checkpoint 4's knobs
    (model size, depth) can reuse the exact same class.
    """

    def __init__(self, n_history: int = 4, hidden: tuple[int, ...] = (64, 64)):
        super().__init__()
        self.n_history = n_history
        in_dim = 2 * n_history
        dims = [in_dim, *hidden, 2]
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(a, b))
            layers.append(nn.ReLU())
        layers.pop()  # drop trailing ReLU on the output
        self.net = nn.Sequential(*layers)
        self.hidden = hidden

    def forward(self, x):
        return self.net(x)


def get_device(prefer: str = "mps") -> torch.device:
    from .backends_torch import get_device as _gd

    return _gd(prefer)


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 512
    lr: float = 1e-3
    val_frac: float = 0.2
    seed: int = 0
    device: str | None = None


def train(model: PositionPredictor, dataset: Dataset, cfg: TrainConfig | None = None):
    """Train `model` on `dataset`. Returns (model, history dict)."""
    cfg = cfg or TrainConfig()
    device = torch.device(cfg.device) if cfg.device else get_device()
    model = model.to(device)

    X = torch.from_numpy(dataset.relative_inputs())
    Y = torch.from_numpy(dataset.relative_targets())

    g = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(len(X), generator=g)
    n_val = int(len(X) * cfg.val_frac)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    Xtr, Ytr = X[train_idx].to(device), Y[train_idx].to(device)
    Xva, Yva = X[val_idx].to(device), Y[val_idx].to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    history = {"train_loss": [], "val_loss": []}

    # Best-validation-checkpoint selection. Training a fixed number of epochs and
    # keeping the *final* weights is a trap for high-capacity models: with Adam at
    # a fixed lr and no regularization they reach a low-val basin early, then drift
    # out and overfit, so the final epoch can be hundreds of times worse than the
    # best one seen. We therefore track the lowest val loss and restore those
    # weights at the end -- the honest "best this capacity achieves" measurement,
    # and the thing that makes the model-size frontier monotonic instead of an
    # artifact of which arbitrary epoch we stopped on.
    import copy

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    n = len(Xtr)
    for _ in range(cfg.epochs):
        model.train()
        order = torch.randperm(n, generator=g).to(device)
        running = 0.0
        for s in range(0, n, cfg.batch_size):
            idx = order[s : s + cfg.batch_size]
            opt.zero_grad()
            pred = model(Xtr[idx])
            loss = loss_fn(pred, Ytr[idx])
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        history["train_loss"].append(running / n)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), Yva).item()
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    history["best_val_loss"] = best_val
    return model, history
