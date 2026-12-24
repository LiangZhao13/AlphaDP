"""Tests verifying the 82.8 m nonlinear MSS OSV is fixed and customization hooks are closed."""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest

import alphadp


def test_vessel_customization_interfaces_are_closed():
    # Removed public exports
    for removed in (
        "BaseVessel",
        "VesselConfig",
        "ThrusterConfig",
        "mss_osv_thruster_config",
        "mss_osv_env_config",
    ):
        assert not hasattr(alphadp, removed), f"alphadp should not export {removed}"

    # EnvConfig constructor rejects vessel and thrusters overrides
    with pytest.raises(TypeError):
        alphadp.EnvConfig(vessel=None)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        alphadp.EnvConfig(thrusters=None)  # type: ignore[call-arg]

    # EnvConfig vessel/thrusters are read-only frozen specs
    cfg = alphadp.EnvConfig()
    with pytest.raises(AttributeError):
        cfg.vessel = None  # type: ignore[misc]
    with pytest.raises(AttributeError):
        cfg.thrusters = None  # type: ignore[misc]
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        cfg.vessel.length = 999.0  # type: ignore[misc]
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        cfg.thrusters.n_max = (1.0, 2.0, 3.0, 4.0)  # type: ignore[misc]

    # EnvConfig.from_dict ignores any vessel/thrusters keys (backward-compatible with checkpoints)
    cfg_rt = alphadp.EnvConfig.from_dict(
        {"vessel": {"length": 999.0, "mass": 1.0}, "thrusters": {"n_max": [1.0, 2.0]}}
    )
    assert cfg_rt.vessel.length == 82.8
    assert cfg_rt.act_dim == 4
    assert cfg_rt.obs_dim == 23

    # Core physics classes accept no arguments and expose read-only matrices
    with pytest.raises(TypeError):
        alphadp.MSSOSVVessel(None)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        alphadp.ThrusterSystem(None)  # type: ignore[call-arg]

    vessel = alphadp.MSSOSVVessel()
    with pytest.raises(AttributeError):
        vessel.M = np.eye(3)  # type: ignore[misc]
    with pytest.raises(ValueError):
        vessel.M[0, 0] = 1.0

    thr = alphadp.ThrusterSystem()
    with pytest.raises(ValueError):
        thr.n_max[0] = 1.0

    # Public constructors/functions expose neither `vessel` nor `thrusters`
    for fn in (
        alphadp.make_env,
        alphadp.make_vec_env,
        alphadp.DPEnv,
        alphadp.VecDPEnv,
        alphadp.GymVecDPEnv,
        alphadp.DPSimulator,
        alphadp.train,
        alphadp.evaluate,
        alphadp.PIDDPController,
        alphadp.MPCDPController,
        alphadp.ThrustAllocator,
    ):
        params = inspect.signature(fn).parameters
        assert "vessel" not in params, f"{fn} unexpectedly exposes 'vessel'"
        assert "thrusters" not in params, f"{fn} unexpectedly exposes 'thrusters'"


def test_mss_osv_model_physics_and_controllers(tmp_path: Path):
    default_cfg = alphadp.EnvConfig()
    assert default_cfg.act_dim == 4
    assert default_cfg.obs_dim == 23
    default_sim = alphadp.DPSimulator(default_cfg, num_envs=1)
    assert isinstance(default_sim.vessel, alphadp.MSSOSVVessel)

    mss_v = alphadp.MSSOSVVessel()
    mss_cfg = alphadp.EnvConfig(disturbance=alphadp.DisturbanceConfig.moderate(), ekf=alphadp.EKFConfig(enabled=True))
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

    # Evaluate PID & MPC on the fixed MSS OSV and check 4-thruster plot generation
    pid = alphadp.PIDDPController()
    mpc = alphadp.MPCDPController()
    r_pid = alphadp.evaluate(
        pid,
        mode="point_to_point",
        target=[6.0, 4.0, 15.0],
        segment_time=30.0,
        env_config=mss_cfg,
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
