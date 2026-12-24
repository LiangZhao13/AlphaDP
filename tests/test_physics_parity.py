"""Physics parity, disturbance direction/magnitude, and EKF observer tests for MSS OSV."""

from __future__ import annotations

import math

import numpy as np

from alphadp.config import DisturbanceConfig, EKFConfig, EnvConfig
from alphadp.physics import DPSimulator, Rzyx, ssa


def _reference_mss_osv_accel(nu: np.ndarray, tau: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Independent scalar reference implementation of the 82.8 m nonlinear MSS OSV."""
    lpp = 82.8
    beam = 19.2
    draft = 6.0
    rho = 1025.0
    c_b = 0.6488815541592662
    x_g = -5.3859196
    t_126 = (60.0, 30.0, 18.0)
    cd_2d = 0.80
    n_strips = 20

    mrb_cg = np.array(
        [
            [6.3622085e6, 0.0, 0.0],
            [0.0, 6.3622085e6, 0.0],
            [0.0, 0.0, 2.72614272e9],
        ],
        dtype=np.float64,
    )
    ma_cg = np.array(
        [
            [4.39143922e5, 0.0, 0.0],
            [0.0, 4.42190867e6, 8.04994655e6],
            [0.0, 8.04994655e6, 1.36113066e9],
        ],
        dtype=np.float64,
    )
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, x_g], [0.0, 0.0, 1.0]], dtype=np.float64)
    MRB = H.T @ mrb_cg @ H
    MA = H.T @ ma_cg @ H
    M = MRB + MA

    d_diag = np.array([M[0, 0] / t_126[0], M[1, 1] / t_126[1], M[2, 2] / t_126[2]], dtype=np.float64)
    D = np.diag(d_diag)
    D[1, 2] = -0.20 * x_g * d_diag[1]
    D[2, 1] = D[1, 2]

    def coriolis(P: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
        u, v, r = float(v_vec[0]), float(v_vec[1]), float(v_vec[2])
        p2v = P[1, 1] * v + P[1, 2] * r
        return np.array([-p2v * r, P[0, 0] * u * r, p2v * u - P[0, 0] * u * v], dtype=np.float64)

    nu_r = nu - current
    u_r, v_r, r_r = float(nu_r[0]), float(nu_r[1]), float(nu_r[2])

    c_rb = coriolis(MRB, nu)
    c_a = coriolis(MA, nu_r)

    wetted = 1.025 * lpp * (c_b * beam + 1.7 * draft)
    re = max(lpp * abs(u_r) / 1e-6, 1e5)
    cf = 0.075 / (math.log10(re) - 2.0) ** 2
    xuu = -0.5 * rho * wetted * 1.1 * cf

    d_force = D @ nu_r
    d_force[0] = (D[0, 0] * math.exp(-3.0 * abs(u_r)) - xuu * abs(u_r)) * u_r

    dx = lpp / n_strips
    yh = 0.0
    nh = 0.0
    for i in range(n_strips):
        x_s = -0.5 * lpp + (i + 0.5) * dx
        v_loc = v_r + r_r * x_s
        uh = abs(v_loc) * v_loc
        yh -= 0.5 * rho * draft * cd_2d * uh * dx
        nh -= 0.5 * rho * draft * cd_2d * uh * x_s * dx
    tau_cf = np.array([0.0, yh, nh], dtype=np.float64)

    return np.linalg.solve(M, tau + tau_cf - c_rb - c_a - d_force)


def test_exact_physics_parity_with_mss_osv_reference():
    """Verify < 1e-11 numerical parity with independent scalar MSS OSV dynamics loop."""
    cfg = EnvConfig(disturbance=DisturbanceConfig.calm(), ekf=EKFConfig(enabled=False))
    sim = DPSimulator(cfg, num_envs=1, seed=12345)
    sim.reset(eta_init=np.array([[0.0, 0.0, 0.42]]), add_noise=False)

    dt = 0.1
    n_max = np.array([140.0, 140.0, 150.0, 200.0], dtype=np.float64)
    k_max = np.array([400e3, 400e3, 420e3, 655e3], dtype=np.float64)
    K = np.diag(k_max / (n_max ** 2))
    a1, a2 = -math.pi / 3.0, math.pi / 3.0
    T_thr = np.array(
        [
            [0.0, 0.0, math.cos(a1), math.cos(a2)],
            [1.0, 1.0, math.sin(a1), math.sin(a2)],
            [37.0, 35.0, -41.4 * math.sin(a1) - 7.0 * math.cos(a1), -41.4 * math.sin(a2) + 7.0 * math.cos(a2)],
        ],
        dtype=np.float64,
    )

    eta_s = sim.eta[0].copy()
    nu_s = sim.nu[0].copy()
    n_s = sim.n_prop[0].copy()
    zero_cur = np.zeros(3, dtype=np.float64)

    rng = np.random.default_rng(12345)
    max_diff = 0.0
    for _ in range(50):
        act = rng.uniform(-1.0, 1.0, size=4)
        n_c = act * n_max
        tau_s = T_thr @ K @ (np.abs(n_s) * n_s)
        nu_dot = _reference_mss_osv_accel(nu_s, tau_s, zero_cur)
        nu_s += dt * nu_dot
        eta_s += dt * (Rzyx(0.0, 0.0, eta_s[2]) @ nu_s)
        eta_s[2] = ssa(eta_s[2])
        n_s = np.clip(n_s + dt * (n_c - n_s) / 1.0, -n_max, n_max)

        sim.step(act, add_noise=False, update_ekf=False)
        diff = max(
            float(np.max(np.abs(eta_s - sim.eta[0]))),
            float(np.max(np.abs(nu_s - sim.nu[0]))),
            float(np.max(np.abs(n_s - sim.n_prop[0]))),
        )
        max_diff = max(max_diff, diff)

    assert max_diff < 1e-11, f"Parity mismatch: max_diff={max_diff}"


def test_disturbance_directions_and_magnitudes():
    """Verify wind, wave drift, and current push vessel in physically right directions."""
    cfg = EnvConfig(
        disturbance=DisturbanceConfig(
            enabled=True,
            wind_speed=10.0,
            wind_dir_deg=90.0,  # blowing towards East (+y when psi=0)
            wind_gust_intensity=0.0,
            wind_dir_std_deg=0.0,
            wave_hs=1.5,
            wave_tp=7.5,
            wave_dir_deg=90.0,  # propagating towards East (+y)
            wave_drift_variation=0.0,
            current_speed=0.4,
            current_dir_deg=0.0,  # flowing towards North (+x)
            current_speed_std=0.0,
            current_dir_std_deg=0.0,
        ),
        ekf=EKFConfig(enabled=False),
    )
    sim = DPSimulator(cfg, num_envs=1, seed=0)
    sim.reset(eta_init=np.array([[0.0, 0.0, 0.0]]), add_noise=False)
    _, diag = sim.step(np.zeros(4), add_noise=False, update_ekf=False, return_diagnostics=True)

    # Beam wind from port blowing East pushes sway +y and positive yaw (s_l > 0)
    assert diag["tau_wind"][0, 1] > 10_000.0
    assert diag["tau_wind"][0, 2] > 0.0
    # Beam wave propagating East pushes sway +y
    assert diag["tau_wave2"][0, 1] > 10_000.0
    # Current flowing North has +u_c
    assert diag["nu_current"][0, 0] == 0.4


def test_ekf_wave_filtering_and_kinematic_estimation():
    """Verify model-free kinematic EKF filters wave noise and tracks velocity/acceleration without M or D."""
    cfg = EnvConfig(
        disturbance=DisturbanceConfig(
            enabled=True,
            wind_speed=8.0,
            wind_dir_deg=90.0,
            wind_gust_intensity=0.0,
            wind_dir_std_deg=0.0,
            wave_hs=1.8,
            wave_tp=7.5,
            wave_dir_deg=90.0,
            wave_drift_variation=0.0,
            current_speed=0.3,
            current_dir_deg=90.0,
            current_speed_std=0.0,
            current_dir_std_deg=0.0,
        ),
        ekf=EKFConfig(enabled=True, wave_filtering=True),
    )
    sim = DPSimulator(cfg, num_envs=1, seed=7)
    sim.reset(eta_init=np.array([[0.0, 0.0, 0.0]]), add_noise=True)

    # Confirm EKF holds no hydrodynamic matrices or vessel reference
    assert not hasattr(sim.ekf, "vessel")
    assert not hasattr(sim.ekf, "M_inv")
    assert not hasattr(sim.ekf, "M_inv_D")

    raw_errs, ekf_errs, vel_errs, acc_y_est, acc_y_true = [], [], [], [], []
    # Run 60 seconds (600 steps)
    for k in range(600):
        _, diag = sim.step(np.zeros(4), add_noise=True, update_ekf=True, return_diagnostics=True)
        assert np.all(np.isfinite(diag["eta_ekf"]))
        assert np.all(np.isfinite(diag["nu_ekf"]))
        assert np.all(np.isfinite(diag["accel_body_ekf"]))
        if k >= 200:
            raw_errs.append(np.hypot(diag["eta_meas"][0, 0] - diag["eta_true"][0, 0], diag["eta_meas"][0, 1] - diag["eta_true"][0, 1]))
            ekf_errs.append(np.hypot(diag["eta_ekf"][0, 0] - diag["eta_true"][0, 0], diag["eta_ekf"][0, 1] - diag["eta_true"][0, 1]))
            vel_errs.append(np.hypot(diag["nu_ekf"][0, 0] - diag["nu_true"][0, 0], diag["nu_ekf"][0, 1] - diag["nu_true"][0, 1]))
            acc_y_est.append(diag["accel_body_ekf"][0, 1])
            acc_y_true.append(diag["accel_body_true"][0, 1])

    raw_rmse = float(np.sqrt(np.mean(np.square(raw_errs))))
    ekf_rmse = float(np.sqrt(np.mean(np.square(ekf_errs))))
    vel_rmse = float(np.sqrt(np.mean(np.square(vel_errs))))
    assert ekf_rmse < raw_rmse * 0.70, f"EKF did not filter waves well: ekf={ekf_rmse:.3f} raw={raw_rmse:.3f}"
    assert vel_rmse < 0.20, f"EKF velocity RMSE too high: vel_rmse={vel_rmse:.3f}"
    # Check sway acceleration estimate tracks positive drift acceleration sign
    assert float(np.mean(acc_y_est[-100:])) > 0.0 and float(np.mean(acc_y_true[-100:])) > 0.0


def test_exact_nonlinear_equivalent_current_load():
    v = sim_vessel = DPSimulator(EnvConfig(), num_envs=1, seed=0).vessel
    eta = np.array([0.0, 0.0, 0.25])
    nu = np.array([0.7, -0.4, 0.03])
    tau = np.array([1.5e5, -8e4, 2e6])
    cur = np.array([0.35, -0.25, 0.0])
    tau_c_nl = v.equivalent_current_load(eta, nu, tau, cur)
    tau_c_lin = v.current_drag_force(cur)
    tau_c_expected = v.M @ (v.acceleration(eta, nu, tau, cur) - v.acceleration(eta, nu, tau, np.zeros(3)))
    assert np.allclose(tau_c_nl, tau_c_expected, atol=1e-9)
    assert not np.allclose(tau_c_nl, tau_c_lin, rtol=1e-2)

