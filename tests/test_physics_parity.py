"""Physics parity, disturbance direction/magnitude, and EKF observer tests."""

from __future__ import annotations

import numpy as np

from alphadp.config import DisturbanceConfig, EKFConfig, EnvConfig
from alphadp.physics import DPSimulator, Rzyx, ssa


def _original_supply_dynamics(x, tau):
    """Verbatim reference from PPO_End2End_DP_FourCorner.ipynb."""
    L = 76.2
    g = 9.81
    mass = 6000e3
    T = np.diag([1, 1, 1 / L])
    Tinv = np.diag([1, 1, L])
    Mbis = np.array([[1.1274, 0, 0], [0, 1.8902, -0.0744], [0, -0.0744, 0.1278]])
    Dbis = np.array([[0.0358, 0, 0], [0, 0.1183, -0.0124], [0, -0.0041, 0.0308]])
    M = mass * (Tinv @ Tinv) @ (T @ Mbis @ Tinv)
    D = mass * (Tinv @ Tinv) @ (np.sqrt(g / L) * T @ Dbis @ Tinv)
    x = x.reshape(-1, 1)
    tau = tau.reshape(-1, 1)
    psi = x[2, 0]
    R_yaw = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    M_inv = np.linalg.inv(M)
    A = np.vstack((np.hstack((np.zeros((3, 3)), R_yaw)), np.hstack((np.zeros((3, 3)), -M_inv @ D))))
    B = np.vstack((np.zeros((3, 3)), M_inv))
    return (A @ x + B @ tau).flatten()


def test_exact_physics_parity_with_baseline():
    """Verify < 1e-11 numerical parity with original scalar supply_dynamics loop."""
    cfg = EnvConfig(disturbance=DisturbanceConfig.calm(), ekf=EKFConfig(enabled=False))
    sim = DPSimulator(cfg, num_envs=1, seed=12345)
    sim.reset(eta_init=np.array([[0.0, 0.0, 0.42]]), add_noise=False)

    dt = 0.1
    n_max = np.array([250, 250, 250, 250, 160, 160], dtype=float)
    K = np.diag([3.2, 3.2, 3.2, 3.2, 31.2, 31.2])
    T_thr = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [30.0, 22.0, -22.0, -30.0, -8.0, 8.0],
        ]
    )

    eta_s = sim.eta[0].copy()
    nu_s = sim.nu[0].copy()
    n_s = sim.n_prop[0].copy()

    rng = np.random.default_rng(12345)
    max_diff = 0.0
    for _ in range(50):
        act = rng.uniform(-1.0, 1.0, size=6)
        n_c = act * n_max
        tau_s = T_thr @ K @ (np.abs(n_s) * n_s)
        xdot = _original_supply_dynamics(np.concatenate([eta_s, nu_s]), tau_s)
        nu_s += dt * xdot[3:6]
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
    _, diag = sim.step(np.zeros(6), add_noise=False, update_ekf=False, return_diagnostics=True)

    # Beam wind from port blowing East pushes sway +y and positive yaw (s_l > 0)
    assert diag["tau_wind"][0, 1] > 10_000.0
    assert diag["tau_wind"][0, 2] > 0.0
    # Beam wave propagating East pushes sway +y
    assert diag["tau_wave2"][0, 1] > 10_000.0
    # Current flowing North has +u_c
    assert diag["nu_current"][0, 0] == 0.4


def test_ekf_wave_filtering_and_bias_tracking():
    """Verify EKF reduces wave-corrupted measurement error and estimates environmental bias."""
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

    raw_errs, ekf_errs, bias_y_est, bias_y_true = [], [], [], []
    # Run 60 seconds (600 steps)
    for k in range(600):
        _, diag = sim.step(np.zeros(6), add_noise=True, update_ekf=True, return_diagnostics=True)
        assert np.all(np.isfinite(diag["eta_ekf"]))
        if k >= 200:
            raw_errs.append(np.hypot(diag["eta_meas"][0, 0] - diag["eta_true"][0, 0], diag["eta_meas"][0, 1] - diag["eta_true"][0, 1]))
            ekf_errs.append(np.hypot(diag["eta_ekf"][0, 0] - diag["eta_true"][0, 0], diag["eta_ekf"][0, 1] - diag["eta_true"][0, 1]))
            bias_y_est.append(diag["bias_body_ekf"][0, 1])
            bias_y_true.append(diag["tau_env_true_y_N"] if "tau_env_true_y_N" in diag else diag["tau_env_true_body"][0, 1])

    raw_rmse = float(np.sqrt(np.mean(np.square(raw_errs))))
    ekf_rmse = float(np.sqrt(np.mean(np.square(ekf_errs))))
    assert ekf_rmse < raw_rmse * 0.75, f"EKF did not filter waves well: ekf={ekf_rmse:.3f} raw={raw_rmse:.3f}"
    # Check bias estimate converges to same sign & reasonable magnitude as true sway load
    final_est = float(np.mean(bias_y_est[-100:]))
    final_true = float(np.mean(bias_y_true[-100:]))
    assert final_est > 0.0 and final_true > 0.0
    assert abs(final_est - final_true) / final_true < 0.35, f"Bias mismatch: est={final_est:.0f}, true={final_true:.0f}"
