"""Tests for the physics-based 3rd-order DPReferenceModel."""

from __future__ import annotations

import numpy as np

import alphadp


def test_reference_model_physics_limits_and_zero_overshoot():
    vessel = alphadp.MSSOSVVessel()
    thr = alphadp.ThrusterSystem()
    rm = alphadp.DPReferenceModel(vessel, thr, num_envs=1)

    assert 0.12 <= rm.wn_xy <= 0.22
    assert 0.12 <= rm.wn_psi <= 0.22
    assert rm.v_max_xy == 0.80
    assert abs(np.rad2deg(rm.v_max_psi) - 4.0) < 1e-6
    assert 0.04 <= rm.a_max_xy <= 0.06

    # Small setpoint: zero overshoot, smooth vel/acc
    rm.reset(eta_init=np.zeros(3))
    sp = np.array([8.0, 0.0, np.deg2rad(30.0)])
    max_x, max_psi, max_v, max_a = 0.0, 0.0, 0.0, 0.0
    for _ in range(500):  # 50 s @ 0.1 s
        eta_d, nu_d, _ = rm.step(sp, 0.1)
        max_x = max(max_x, float(eta_d[0, 0]))
        max_psi = max(max_psi, float(np.rad2deg(eta_d[0, 2])))
        max_v = max(max_v, float(np.hypot(rm.eta_d_dot[0, 0], rm.eta_d_dot[0, 1])))
        max_a = max(max_a, float(np.hypot(rm.eta_d_ddot[0, 0], rm.eta_d_ddot[0, 1])))
    assert abs(rm.eta_d[0, 0] - 8.0) < 0.05
    assert abs(np.rad2deg(rm.eta_d[0, 2]) - 30.0) < 0.2
    assert max_x <= 8.0 + 1e-6
    assert max_psi <= 30.0 + 1e-6
    assert max_v <= rm.v_max_xy + 1e-9
    assert max_a <= rm.a_max_xy + 1e-9

    # Large setpoint: strict speed/accel saturation and zero overshoot
    rm.reset(eta_init=np.zeros(3))
    sp_big = np.array([50.0, 0.0, np.deg2rad(150.0)])
    max_v_big, max_r_big, max_x_big = 0.0, 0.0, 0.0
    for _ in range(1200):  # 120 s
        rm.step(sp_big, 0.1)
        max_v_big = max(max_v_big, float(np.hypot(rm.eta_d_dot[0, 0], rm.eta_d_dot[0, 1])))
        max_r_big = max(max_r_big, float(abs(rm.eta_d_dot[0, 2])))
        max_x_big = max(max_x_big, float(rm.eta_d[0, 0]))
    assert abs(rm.eta_d[0, 0] - 50.0) < 0.05
    assert abs(np.rad2deg(rm.eta_d[0, 2]) - 150.0) < 0.2
    assert max_x_big <= 50.0 + 1e-6
    assert max_v_big <= rm.v_max_xy + 1e-9
    assert max_r_big <= rm.v_max_psi + 1e-9


def test_reference_model_disabled_passthrough():
    vessel = alphadp.MSSOSVVessel()
    thr = alphadp.ThrusterSystem()
    rm = alphadp.DPReferenceModel(vessel, thr, config=alphadp.ReferenceModelConfig(enabled=False), num_envs=2)
    rm.reset(eta_init=np.zeros((2, 3)))
    sp = np.array([[5.0, -3.0, 0.4], [1.0, 2.0, -0.2]])
    eta_d, nu_d, nu_dd = rm.step(sp, 0.1)
    assert np.allclose(eta_d, sp)
    assert np.allclose(nu_d, 0.0)
    assert np.allclose(nu_dd, 0.0)


def test_evaluate_logs_smooth_reference_and_setpoint():
    pid = alphadp.PIDDPController()
    ev = alphadp.evaluate(
        pid,
        mode="point_to_point",
        start=[0.0, 0.0, 0.0],
        target=[8.0, 4.0, 20.0],
        segment_time=20.0,
        disturbance="moderate",
        save_plots=False,
        verbose=False,
    )
    for col in ("x_sp_m", "y_sp_m", "psi_sp_deg", "x_ref_m", "y_ref_m", "u_ref_mps", "sp_pos_err_true_m"):
        assert col in ev.signals.columns
    # Smooth reference should NOT jump instantaneously on step 0
    assert abs(ev.signals["x_ref_m"].iloc[0]) < 0.05
    assert ev.signals["x_sp_m"].iloc[0] == 8.0
