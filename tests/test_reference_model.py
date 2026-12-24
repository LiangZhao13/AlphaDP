"""Tests for the model-free 3rd-order DPReferenceModel."""

from __future__ import annotations

import numpy as np

import alphadp


def test_reference_model_engineering_defaults_and_zero_overshoot():
    rm = alphadp.DPReferenceModel(num_envs=1)

    assert abs(rm.wn_xy - 0.199) < 1e-9
    assert abs(rm.wn_psi - 0.201) < 1e-9
    assert abs(rm.v_max_xy - 0.80) < 1e-9
    assert abs(np.rad2deg(rm.v_max_psi) - 4.0) < 1e-6
    assert abs(rm.a_max_xy - 0.0474) < 1e-9
    assert abs(np.rad2deg(rm.a_max_psi) - 0.465) < 1e-6

    # Legacy checkpoints with None overrides cleanly fall back to engineering defaults
    legacy_cfg = alphadp.ReferenceModelConfig.from_dict(
        {"enabled": True, "wn_xy": None, "accel_budget_xy": 0.6, "v_max_xy": 0.90}
    )
    assert abs(legacy_cfg.wn_xy - 0.199) < 1e-9
    assert abs(legacy_cfg.v_max_xy - 0.90) < 1e-9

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
    rm = alphadp.DPReferenceModel(config=alphadp.ReferenceModelConfig(enabled=False), num_envs=2)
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


def test_nu_d_dot_rotational_derivative_and_saturation_consistency():
    rm = alphadp.DPReferenceModel(num_envs=1)
    rm.reset(eta_init=np.zeros(3))
    sp = np.array([10.0, 6.0, np.deg2rad(30.0)])
    dt = 0.01

    # Simultaneous translation + yaw: compare analytical nu_d_dot against finite diff of nu_d
    max_err_free = 0.0
    for k in range(2000):  # 20 s
        nu_prev = rm.nu_d[0].copy()
        rm.step(sp, dt)
        nu_curr = rm.nu_d[0].copy()
        nu_dd_fd = (nu_curr - nu_prev) / dt
        nu_dd_an = rm.nu_d_dot[0]
        if k > 10:
            max_err_free = max(max_err_free, float(np.max(np.abs(nu_an := nu_dd_an - nu_dd_fd))))
            assert np.isfinite(nu_an).all()
    assert max_err_free < 5e-3, f"nu_d_dot mismatch vs finite difference: {max_err_free}"

    # Verify body-frame rotation term matters (non-zero r_d * v_d contribution)
    rm.reset(eta_init=np.zeros(3))
    rm.step(np.array([50.0, 20.0, np.deg2rad(120.0)]), 0.1)
    for _ in range(300):
        rm.step(np.array([50.0, 20.0, np.deg2rad(120.0)]), 0.1)
    # In velocity-clamped cruise, NED acceleration is ~0 but rotating frame term stays accurate
    nu_prev = rm.nu_d[0].copy()
    rm.step(np.array([50.0, 20.0, np.deg2rad(120.0)]), 0.01)
    nu_curr = rm.nu_d[0].copy()
    assert np.allclose(rm.nu_d_dot[0], (nu_curr - nu_prev) / 0.01, atol=5e-3)


def test_nu_d_in_body_basis_alignment():
    # Expert example: ref heading=0 deg, vessel heading=30 deg, both moving 0.5 m/s North
    rm = alphadp.DPReferenceModel(num_envs=1)
    rm.reset(eta_init=np.array([0.0, 0.0, 0.0]), vel_init=np.array([0.5, 0.0, 0.0]))
    psi_vessel = np.deg2rad(30.0)
    nu_vessel = np.array([0.5 * np.cos(psi_vessel), -0.5 * np.sin(psi_vessel), 0.0])
    nu_ref_b = rm.nu_d_in_body(psi_vessel)[0]
    assert np.allclose(nu_ref_b, nu_vessel, atol=1e-12)


def test_disabled_reference_model_has_no_delay():
    class _CaptureController(alphadp.BaseDPController):
        algo_name = "CAP"

        def __init__(self):
            self.refs = []

        def compute_action(self, eta_est, nu_est, eta_ref, n_prop, bias_body_est=None, dt=0.5, nu_ref=None, nu_ref_dot=None):
            self.refs.append(eta_ref.copy())
            return np.zeros(4, dtype=np.float64)

    cap = _CaptureController()
    cfg = alphadp.EnvConfig(reference_model=alphadp.ReferenceModelConfig(enabled=False))
    alphadp.evaluate(
        cap,
        waypoints=[[5.0, 0.0, 0.0], [5.0, 8.0, 15.0]],
        segment_time=2.0,
        env_config=cfg,
        disturbance="calm",
        save_plots=False,
        verbose=False,
    )
    # First control call sees first waypoint immediately; first call after switch (idx 4 at t=2.0s) sees second waypoint
    assert np.allclose(cap.refs[0], [5.0, 0.0, 0.0])
    assert np.allclose(cap.refs[4], [5.0, 8.0, np.deg2rad(15.0)])

    # VecDPEnv.reset with disabled ref model initializes eta_ref directly to eta_sp
    vec = alphadp.VecDPEnv(config=cfg, num_envs=4, seed=7)
    vec.reset(seed=7)
    assert np.allclose(vec.eta_ref, vec.eta_sp)

