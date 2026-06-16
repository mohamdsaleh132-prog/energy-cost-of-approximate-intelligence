"""Checkpoint 1 correctness tests.

These prove the discrete integrator is physically right and demonstrate the
calculus connection: as the timestep shrinks, the discrete trajectory
converges to the analytic (continuous) solution.
"""

from __future__ import annotations

import numpy as np

from partsim import SimConfig, Simulation
from partsim.integrators import semi_implicit_euler_step
from partsim.physics import analytic_position, analytic_trajectory, apex_time


def _run_free_flight(dt, n_steps, n_particles=8, seed=1):
    cfg = SimConfig(dt=dt, n_steps=n_steps, n_particles=n_particles, seed=seed, floor_bounce=False)
    history = Simulation(cfg).run()
    pos0, vel0 = cfg.sample_initial_state()
    exact = analytic_trajectory(pos0, vel0, cfg.accel, dt, n_steps)
    return history, exact


def test_integrator_matches_analytic_within_tolerance():
    """At a reasonable dt the integrator tracks the closed form closely."""
    history, exact = _run_free_flight(dt=0.005, n_steps=200)
    max_err = np.linalg.norm(history - exact, axis=2).max()
    assert max_err < 5e-2, f"max error {max_err} too large"


def test_error_decreases_as_dt_shrinks():
    """The calculus point: halving dt reduces integration error.

    Compare error at a fixed physical time t=1.0s for successively smaller dt.
    Semi-implicit Euler is first-order, so error should drop roughly in
    proportion to dt; we only assert it strictly decreases.
    """
    t_final = 1.0
    errors = []
    for dt in (0.04, 0.02, 0.01, 0.005):
        n_steps = round(t_final / dt)
        history, exact = _run_free_flight(dt=dt, n_steps=n_steps)
        errors.append(np.linalg.norm(history[-1] - exact[-1], axis=1).mean())

    for finer, coarser in zip(errors[1:], errors[:-1]):
        assert finer < coarser, f"error did not decrease: {errors}"


def test_convergence_is_approximately_first_order():
    """Halving dt should roughly halve the error for first-order Euler."""
    t_final = 1.0
    dt_a, dt_b = 0.02, 0.01
    h_a, e_a = _run_free_flight(dt=dt_a, n_steps=round(t_final / dt_a))
    h_b, e_b = _run_free_flight(dt=dt_b, n_steps=round(t_final / dt_b))
    err_a = np.linalg.norm(h_a[-1] - e_a[-1], axis=1).mean()
    err_b = np.linalg.norm(h_b[-1] - e_b[-1], axis=1).mean()
    ratio = err_a / err_b
    assert 1.5 < ratio < 2.5, f"convergence ratio {ratio} not ~2 (first order)"


def test_projectile_apex_symmetry():
    """A vertically-launched projectile peaks at t = v0_y / g and is symmetric."""
    g = 9.81
    v0_y = 9.81  # apex at t = 1.0s
    dt = 0.001
    n_steps = 2000  # 2.0s: up and back down
    pos = np.array([[0.0, 0.0]])
    vel = np.array([[0.0, v0_y]])
    accel = np.array([0.0, -g])

    heights = [0.0]
    p, v = pos, vel
    for _ in range(n_steps):
        p, v = semi_implicit_euler_step(p, v, accel, dt)
        heights.append(p[0, 1])
    heights = np.array(heights)

    t_peak = float(np.argmax(heights)) * dt
    assert abs(t_peak - apex_time(v0_y, g)) < 2e-2

    # Returns to launch height near t = 2 * apex_time.
    landing_idx = np.argmin(np.abs(heights[n_steps // 2:])) + n_steps // 2
    t_land = landing_idx * dt
    assert abs(t_land - 2 * apex_time(v0_y, g)) < 5e-2


def test_step_does_not_mutate_inputs():
    pos = np.array([[1.0, 2.0]])
    vel = np.array([[3.0, 4.0]])
    accel = np.array([0.0, -9.81])
    pos_copy, vel_copy = pos.copy(), vel.copy()
    semi_implicit_euler_step(pos, vel, accel, 0.01)
    assert np.array_equal(pos, pos_copy)
    assert np.array_equal(vel, vel_copy)


def test_analytic_position_zero_time_is_initial():
    pos0 = np.array([[2.0, 3.0], [0.0, 1.0]])
    vel0 = np.array([[1.0, 0.0], [-1.0, 2.0]])
    accel = np.array([0.0, -9.81])
    np.testing.assert_allclose(analytic_position(pos0, vel0, accel, 0.0), pos0)
