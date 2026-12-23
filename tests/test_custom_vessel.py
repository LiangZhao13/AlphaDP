"""Tests for the 3-level custom vessel API and nonlinear MSS 82.8 m OSV model."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import alphadp


class _SimpleCustomVessel(alphadp.BaseVessel):
    """Minimal user-defined Level 3 vessel implementing only `acceleration()`."""

    def __init__(self, mass: float = 2_000_000.0):
        self.mass = mass
        self.config = alphadp.VesselConfig(length=40.0, beam=10.0, draft=3.5, mass=mass, a_fw=80.0, a_lw=240.0)
        self._m = np.diag([mass, 1.5 * mass, 1.5 * mass * (12.0 ** 2)])
        self._d = np.diag([8e4, 1.8e5, 4e7])

    def acceleration(self, eta: np.ndarray, nu: np.ndarray, tau: np.ndarray, current: np.ndarray) -> np.ndarray:
        nu_rel = nu - current
        quad_drag = 2e4 * np.abs(nu_rel) * nu_rel
        return np.linalg.solve(self._m, tau - self._d @ nu_rel - quad_drag)


def test_level1_and_level2_custom_config():
    # Level 1: custom VesselConfig
    v_cfg = alphadp.VesselConfig(length=55.0, mass=3500e3, a_fw=150.0, a_lw=420.0)
    # Level 2: custom 4-thruster ThrusterConfig with fixed azimuth angles
    t_cfg = alphadp.ThrusterConfig(
        types=("T", "T", -math.pi / 4, math.pi / 4),
        l_x=(22.0, 18.0, -27.5, -27.5),
        l_y=(0.0, 0.0, 5.0, -5.0),
        k_thr=(4.0, 4.0, 18.0, 18.0),
        n_max=(200.0, 200.0, 160.0, 160.0),
    )
    # Round-trip JSON/dict preserves float azimuth angles
    t_rt = alphadp.ThrusterConfig.from_dict(t_cfg.to_dict())
    assert isinstance(t_rt.types[2], float) and abs(t_rt.types[2] + math.pi / 4) < 1e-12

    env_cfg = alphadp.EnvConfig(vessel=v_cfg, thrusters=t_cfg)
    env = alphadp.make_env(env_config=env_cfg, disturbance="moderate", ekf=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (9 + 3 + 2 * 4 + 3,)
    obs2, rew, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
    assert obs2.shape == obs.shape and np.isfinite(rew)


def test_level3_base_vessel_auto_linearization_and_env():
    vessel = _SimpleCustomVessel()
    # Auto-linearized M and D must match analytical equilibrium values closely
    assert np.allclose(vessel.M, vessel._m, rtol=1e-2)
    assert np.allclose(vessel.D, vessel._d, rtol=1e-2)

    thr = alphadp.ThrusterConfig(
        types=("T", "T", "M", "M"),
        l_x=(16.0, -16.0, -20.0, -20.0),
        l_y=(0.0, 0.0, 4.0, -4.0),
        k_thr=(3.0, 3.0, 15.0, 15.0),
        n_max=(180.0, 180.0, 150.0, 150.0),
    )
    env = alphadp.make_env(vessel=vessel, thrusters=thr, disturbance="moderate", ekf=True)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (23,)
    for _ in range(5):
        obs, rew, term, trunc, _ = env.step(np.array([0.2, -0.1, 0.3, 0.3], dtype=np.float32))
        assert np.all(np.isfinite(obs)) and np.isfinite(rew)


def test_mss_osv_model_physics_and_controllers(tmp_path: Path):
    default_cfg = alphadp.EnvConfig()
    assert default_cfg.act_dim == 4
    assert default_cfg.obs_dim == 23
    default_sim = alphadp.DPSimulator(default_cfg, num_envs=1)
    assert isinstance(default_sim.vessel, alphadp.MSSOSVVessel)

    mss_v = alphadp.MSSOSVVessel()
    mss_cfg = alphadp.mss_osv_env_config(disturbance="moderate", ekf=True)
    assert mss_cfg.act_dim == 4
    assert mss_cfg.obs_dim == 23

    # Check scalar vs batched parity and symmetry / positive definiteness of M
    assert np.allclose(mss_v.M, mss_v.M.T, atol=1e-6)
    assert np.all(np.linalg.eigvalsh(mss_v.M) > 0)

    eta = np.array([1.0, -2.0, 0.3])
    nu = np.array([0.6, -0.3, 0.05])
    tau = np.array([2e5, -1.5e5, 3e6])
    cur = np.array([0.2, 0.1, 0.0])
    a_single = mss_v.acceleration(eta, nu, tau, cur)
    a_batch = mss_v.acceleration_batch(eta[None, :], nu[None, :], tau[None, :], cur[None, :])[0]
    assert np.allclose(a_single, a_batch, atol=1e-12)
    assert np.all(np.isfinite(a_single))

    # Nonlinear drag opposes pure translational velocity (r=0 avoids Coriolis term v*r)
    a_zero = mss_v.acceleration(np.zeros(3), np.array([1.0, 0.5, 0.0]), np.zeros(3), np.zeros(3))
    assert a_zero[0] < 0 and a_zero[1] < 0

    # Evaluate PID & MPC on MSS OSV and check 4-thruster plot generation
    pid = alphadp.PIDDPController(vessel=mss_v, thrusters=mss_cfg.thrusters)
    mpc = alphadp.MPCDPController(vessel=mss_v, thrusters=mss_cfg.thrusters)
    r_pid = alphadp.evaluate(
        pid,
        mode="point_to_point",
        target=[6.0, 4.0, 15.0],
        segment_time=30.0,
        env_config=mss_cfg,
        vessel=mss_v,
        disturbance="moderate",
        save_dir=tmp_path / "mss_pid",
        save_plots=True,
        show_plots=False,
        verbose=False,
    )
    r_mpc = alphadp.evaluate(
        mpc,
        mode="point_to_point",
        target=[6.0, 4.0, 15.0],
        segment_time=30.0,
        env_config=mss_cfg,
        vessel=mss_v,
        disturbance="moderate",
        save_plots=False,
        show_plots=False,
        verbose=False,
    )
    assert np.isfinite(r_pid.metrics["mean_pos_err_m"])
    assert np.isfinite(r_mpc.metrics["mean_pos_err_m"])
    assert "n_actual_4_rpm" in r_pid.signals.columns
    assert "n_actual_5_rpm" not in r_pid.signals.columns
    assert (tmp_path / "mss_pid" / "tracking_and_thrusters.png").exists()
