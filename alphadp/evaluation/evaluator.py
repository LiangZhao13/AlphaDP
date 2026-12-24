"""Unified AlphaDP evaluation interface for four-corner and point-to-point DP tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from alphadp.algorithms import BaseDPAlgorithm, load_checkpoint, wrap_policy
from alphadp.config import (
    DEFAULT_FOUR_CORNER_WAYPOINTS,
    DisturbanceConfig,
    EKFConfig,
    EnvConfig,
)
from alphadp.controllers.base import BaseDPController
from alphadp.envs.observation import build_observation
from alphadp.envs.reward import RewardBuilder, RewardContext, compute_dp_reward
from alphadp.evaluation.plotting import animate_trajectory, plot_eval_report
from alphadp.physics.math_utils import ssa
from alphadp.physics.reference_model import DPReferenceModel
from alphadp.physics.simulator import DPSimulator


@dataclass
class EvalResult:
    """Container returned by `alphadp.evaluate(...)`."""

    mode: str
    algo: str
    signals: pd.DataFrame
    segment_summary: pd.DataFrame
    metrics: dict[str, Any]
    save_dir: Path | None = None
    saved_files: list[Path] = field(default_factory=list)


def _compute_settling_time(
    time_s: np.ndarray,
    pos_err: np.ndarray,
    yaw_err_deg: np.ndarray,
    pos_tol: float = 0.5,
    yaw_tol_deg: float = 2.0,
    min_hold_time_s: float = 10.0,
) -> tuple[float | None, str, float]:
    """Compute settling time requiring continuous hold inside tolerance until the end.

    Returns `(settling_time_s, status, hold_duration_s)` where `status` is one of:
      - `"settled"`: remained inside tolerance continuously for >= `min_hold_time_s`.
      - `"insufficient_hold_time"`: inside tolerance at the end, but for < `min_hold_time_s`.
      - `"not_settled"`: outside tolerance at the end of the evaluation window.
    """
    inside = (pos_err <= pos_tol) & (yaw_err_deg <= yaw_tol_deg)
    if not np.any(inside) or not bool(inside[-1]):
        return None, "not_settled", 0.0
    outside_idx = np.where(~inside)[0]
    if len(outside_idx) == 0:
        t_enter = float(time_s[0])
    else:
        t_enter = float(time_s[int(outside_idx[-1]) + 1])
    hold_s = float(time_s[-1] - t_enter)
    if hold_s + 1e-9 < float(min_hold_time_s):
        return None, "insufficient_hold_time", hold_s
    return t_enter, "settled", hold_s


def evaluate(
    model: BaseDPAlgorithm | BaseDPController | str | Path | Callable | Any,
    mode: str = "four_corner",
    target: Sequence[float] | None = None,
    start: Sequence[float] | None = None,
    waypoints: Sequence[Sequence[float]] | None = None,
    segment_time: float | None = None,
    env_config: EnvConfig | None = None,
    disturbance: DisturbanceConfig | str | None = None,
    ekf_config: EKFConfig | None = None,
    reward_fn: Callable[[RewardContext], Any] | RewardBuilder | None = None,
    min_hold_time_s: float = 10.0,
    save_dir: str | Path | None = None,
    seed: int = 42,
    save_plots: bool = True,
    show_plots: bool = False,
    animate: bool = False,
    verbose: bool = True,
    device: str | None = None,
) -> EvalResult:
    """Evaluate a trained AlphaDP agent, classical controller, or custom policy.

    Logs every vessel, reference-model, EKF, disturbance, and thruster signal at full
    `dt=0.1 s` resolution, computes summary metrics, saves CSV/JSON/TXT artifacts, and
    generates diagnostic plots.
    """
    active_reward_fn = reward_fn
    is_classical = isinstance(model, BaseDPController)
    if is_classical:
        agent: Any = model
        cfg = EnvConfig.from_dict(env_config.to_dict()) if env_config is not None else EnvConfig()
    elif isinstance(model, (str, Path)):
        agent, metadata = load_checkpoint(model, device=device)
        if env_config is None and "env_config" in metadata:
            cfg = EnvConfig.from_dict(metadata["env_config"])
        elif env_config is not None:
            cfg = EnvConfig.from_dict(env_config.to_dict())
        else:
            cfg = EnvConfig()
        if active_reward_fn is None:
            spec = metadata.get("reward_spec")
            if isinstance(spec, dict) and spec.get("type") == "RewardBuilder":
                active_reward_fn = RewardBuilder.from_dict(spec)
    else:
        agent = wrap_policy(model, device=device)
        cfg = EnvConfig.from_dict(env_config.to_dict()) if env_config is not None else EnvConfig()

    # Override disturbance / EKF settings for flexible stress-testing
    if isinstance(disturbance, str):
        preset = disturbance.strip().lower()
        if preset == "calm":
            cfg.disturbance = DisturbanceConfig.calm()
        elif preset == "moderate":
            cfg.disturbance = DisturbanceConfig.moderate()
        elif preset == "rough":
            cfg.disturbance = DisturbanceConfig.rough()
        else:
            raise ValueError(f"Unknown disturbance preset '{disturbance}'. Use calm/moderate/rough.")
    elif isinstance(disturbance, DisturbanceConfig):
        cfg.disturbance = DisturbanceConfig.from_dict(disturbance.to_dict())
    else:
        # By default disable reset randomization during evaluation for reproducible tests
        cfg.disturbance.randomize_on_reset = False

    if ekf_config is not None:
        cfg.ekf = EKFConfig.from_dict(ekf_config.to_dict())

    # Validate waypoint sequence based on mode
    mode_key = mode.strip().lower()
    if waypoints is not None:
        wp_deg = np.asarray(waypoints, dtype=np.float64)
        seg_time_s = float(50.0 if segment_time is None else segment_time)
    elif mode_key == "four_corner":
        wp_deg = np.asarray(DEFAULT_FOUR_CORNER_WAYPOINTS, dtype=np.float64)
        seg_time_s = float(50.0 if segment_time is None else segment_time)
    elif mode_key in ("point_to_point", "p2p"):
        mode_key = "point_to_point"
        tgt = [10.0, 8.0, 30.0] if target is None else list(target)
        wp_deg = np.asarray([tgt], dtype=np.float64)
        seg_time_s = float(120.0 if segment_time is None else segment_time)
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'four_corner' or 'point_to_point'.")

    if wp_deg.ndim != 2 or wp_deg.shape[1] != 3:
        raise ValueError("Waypoints must have shape (K, 3) as [north_m, east_m, heading_deg].")

    start_deg = np.array([0.0, 0.0, 0.0] if start is None else start, dtype=np.float64)
    init_eta = np.array([start_deg[0], start_deg[1], np.deg2rad(start_deg[2])], dtype=np.float64)
    targets = wp_deg.copy()
    targets[:, 2] = np.deg2rad(targets[:, 2])

    dt = cfg.dt
    action_repeat = cfg.action_repeat
    segment_steps = int(round(seg_time_s / dt))
    total_steps = segment_steps * len(targets)

    sim = DPSimulator(cfg, num_envs=1, seed=seed)
    sim.reset(eta_init=init_eta[None, :], add_noise=True)
    ref_model = DPReferenceModel(sim.vessel, sim.thrusters, config=cfg.reference_model, num_envs=1)
    ref_init = init_eta if cfg.reference_model.enabled else targets[0]
    ref_model.reset(eta_init=ref_init[None, :])
    if is_classical:
        agent.reset()

    prev_action = np.zeros(cfg.act_dim, dtype=np.float64)
    action_np = np.zeros(cfg.act_dim, dtype=np.float64)
    ctrl_eta_start = init_eta.copy()
    ctrl_eta_d_start = ref_init.copy()
    ctrl_prev_action = prev_action.copy()

    agent.set_eval_mode()
    rows: list[dict[str, float | int]] = []
    eval_reward = 0.0
    n_max = sim.thrusters.n_max
    ref_enabled = bool(cfg.reference_model.enabled)

    for step in range(total_steps):
        segment = step // segment_steps
        eta_sp = targets[segment]

        # When reference model is disabled, update eta_d immediately before control to avoid 1-period delay
        if not ref_enabled:
            ref_model.step(eta_sp[None, :], dt)

        if step % action_repeat == 0:
            eta_est, nu_est, bias_est = sim.get_feedback()
            eta_d = ref_model.eta_d[0].copy()
            nu_d_body = ref_model.nu_d_in_body(eta_est[0, 2])[0]
            nu_d_dot_body = ref_model.nu_d_dot_in_body(eta_est[0, 2], nu_est[0, 2])[0]
            if is_classical:
                action_raw = agent.compute_action(
                    eta_est=eta_est[0],
                    nu_est=nu_est[0],
                    eta_ref=eta_d,
                    n_prop=sim.n_prop[0],
                    bias_body_est=bias_est[0],
                    dt=cfg.control_dt,
                    nu_ref=nu_d_body,
                    nu_ref_dot=nu_d_dot_body,
                )
            else:
                obs = build_observation(
                    eta_est=eta_est[0],
                    nu_est=nu_est[0],
                    n_prop=sim.n_prop[0],
                    prev_action=prev_action,
                    eta_ref=eta_d,
                    n_max=n_max,
                    bias_body_est=bias_est[0],
                    include_bias=cfg.include_bias_in_obs,
                    nu_ref=nu_d_body,
                    include_ref_vel=cfg.include_ref_vel_in_obs,
                )
                action_raw = agent.select_action(obs, deterministic=True)
            action_np = np.clip(action_raw, -1.0, 1.0).astype(np.float64)
            ctrl_eta_start = sim.eta[0].copy()
            ctrl_eta_d_start = eta_d.copy()
            ctrl_prev_action = prev_action.copy()

        if ref_enabled:
            ref_model.step(eta_sp[None, :], dt)
        eta_d_curr = ref_model.eta_d[0].copy()
        nu_d_curr = ref_model.nu_d[0]

        _, diag = sim.step(action_np[None, :], add_noise=True, update_ekf=cfg.ekf.enabled, return_diagnostics=True)
        assert diag is not None

        eta_t = diag["eta_true"][0]
        nu_t = diag["nu_true"][0]
        eta_wf = diag["eta_wf_true"][0]
        eta_m = diag["eta_meas"][0]
        eta_e = diag["eta_ekf"][0]
        nu_e = diag["nu_ekf"][0]
        eta_wf_e = diag["eta_wf_ekf"][0]
        bias_ned_e = diag["bias_ned_ekf"][0]
        bias_body_e = diag["bias_body_ekf"][0]
        n_act = diag["n_actual"][0]
        n_cmd = diag["n_command"][0]
        thr_f = diag["thr_forces"][0]
        tau_thr = diag["tau_thr"][0]
        tau_wind = diag["tau_wind"][0]
        tau_wave2 = diag["tau_wave2"][0]
        tau_curr = diag["tau_curr_eq"][0]
        tau_env = diag["tau_env_true_body"][0]
        tau_lumped = diag["tau_ekf_lumped_body"][0]

        if not np.all(np.isfinite(np.r_[eta_t, nu_t, n_act])):
            raise FloatingPointError(f"Non-finite vessel state encountered at step {step}.")

        if (step + 1) % action_repeat == 0:
            nu_d_body_true = ref_model.nu_d_in_body(eta_t[2])[0]
            if active_reward_fn is None:
                d_prev = float(np.linalg.norm(ctrl_eta_d_start[:2] - ctrl_eta_start[:2]))
                theta_prev = float(abs(ssa(ctrl_eta_d_start[2] - ctrl_eta_start[2])))
                d_curr = float(np.linalg.norm(eta_d_curr[:2] - eta_t[:2]))
                theta_curr = float(abs(ssa(eta_d_curr[2] - eta_t[2])))
                eval_reward += float(
                    compute_dp_reward(
                        d_prev=d_prev,
                        theta_prev=theta_prev,
                        d_curr=d_curr,
                        theta_curr=theta_curr,
                        nu=nu_t,
                        action=action_np,
                        prev_action=ctrl_prev_action,
                        config=cfg.reward,
                        include_progress=True,
                        nu_ref=nu_d_body_true,
                    )
                )
            else:
                ctx = RewardContext.from_step(
                    eta=eta_t,
                    eta_prev=ctrl_eta_start,
                    eta_ref=eta_d_curr,
                    nu=nu_t,
                    action=action_np,
                    prev_action=ctrl_prev_action,
                    n_prop=n_act,
                    n_max=n_max,
                    tau_thr=tau_thr,
                    nu_ref=nu_d_body_true,
                    eta_ref_prev=ctrl_eta_d_start,
                )
                eval_reward += float(np.asarray(active_reward_fn(ctx), dtype=np.float64))
            prev_action = action_np.copy()

        row: dict[str, float | int] = {
            "step": step,
            "time_s": (step + 1) * dt,
            "segment_id": segment + 1,
            # Operator setpoints (step waypoints)
            "x_sp_m": eta_sp[0],
            "y_sp_m": eta_sp[1],
            "psi_sp_rad": eta_sp[2],
            "psi_sp_deg": float(np.rad2deg(eta_sp[2])),
            # Smooth physics-based reference trajectory
            "x_ref_m": eta_d_curr[0],
            "y_ref_m": eta_d_curr[1],
            "psi_ref_rad": eta_d_curr[2],
            "psi_ref_deg": float(np.rad2deg(eta_d_curr[2])),
            "u_ref_mps": float(nu_d_curr[0]),
            "v_ref_mps": float(nu_d_curr[1]),
            "r_ref_radps": float(nu_d_curr[2]),
            # True low-frequency pose & velocity
            "x_true_m": eta_t[0],
            "y_true_m": eta_t[1],
            "psi_true_rad": eta_t[2],
            "psi_true_deg": float(np.rad2deg(eta_t[2])),
            "u_true_mps": nu_t[0],
            "v_true_mps": nu_t[1],
            "r_true_radps": nu_t[2],
            # 1st-order wave-frequency motion
            "x_wf_m": eta_wf[0],
            "y_wf_m": eta_wf[1],
            "psi_wf_deg": float(np.rad2deg(eta_wf[2])),
            # Raw sensor measurement (LF + WF + noise)
            "x_meas_m": eta_m[0],
            "y_meas_m": eta_m[1],
            "psi_meas_rad": eta_m[2],
            "psi_meas_deg": float(np.rad2deg(eta_m[2])),
            # EKF estimates
            "x_ekf_m": eta_e[0],
            "y_ekf_m": eta_e[1],
            "psi_ekf_rad": eta_e[2],
            "psi_ekf_deg": float(np.rad2deg(eta_e[2])),
            "u_ekf_mps": nu_e[0],
            "v_ekf_mps": nu_e[1],
            "r_ekf_radps": nu_e[2],
            "x_wf_ekf_m": eta_wf_e[0],
            "y_wf_ekf_m": eta_wf_e[1],
            "psi_wf_ekf_deg": float(np.rad2deg(eta_wf_e[2])),
            "bias_ned_ekf_x_N": bias_ned_e[0],
            "bias_ned_ekf_y_N": bias_ned_e[1],
            "bias_ned_ekf_n_Nm": bias_ned_e[2],
            "bias_ekf_x_N": bias_body_e[0],
            "bias_ekf_y_N": bias_body_e[1],
            "bias_ekf_n_Nm": bias_body_e[2],
            # Backward-compatible convenient aliases
            "x_m": eta_e[0],
            "y_m": eta_e[1],
            "psi_rad": eta_e[2],
            "psi_deg": float(np.rad2deg(eta_e[2])),
            # Tracking errors (vs smooth reference eta_d)
            "pos_err_true_m": float(np.linalg.norm(eta_d_curr[:2] - eta_t[:2])),
            "yaw_err_true_deg": float(abs(np.rad2deg(ssa(eta_d_curr[2] - eta_t[2])))),
            "pos_err_m": float(np.linalg.norm(eta_d_curr[:2] - eta_e[:2])),
            "yaw_err_deg": float(abs(np.rad2deg(ssa(eta_d_curr[2] - eta_e[2])))),
            # Setpoint errors (vs operator waypoint eta_sp)
            "sp_pos_err_true_m": float(np.linalg.norm(eta_sp[:2] - eta_t[:2])),
            "sp_yaw_err_true_deg": float(abs(np.rad2deg(ssa(eta_sp[2] - eta_t[2])))),
            # Forces & moments (body frame)
            "tau_thruster_x_N": tau_thr[0],
            "tau_thruster_y_N": tau_thr[1],
            "tau_thruster_n_Nm": tau_thr[2],
            "tau_wind_x_N": tau_wind[0],
            "tau_wind_y_N": tau_wind[1],
            "tau_wind_n_Nm": tau_wind[2],
            "tau_wave2_x_N": tau_wave2[0],
            "tau_wave2_y_N": tau_wave2[1],
            "tau_wave2_n_Nm": tau_wave2[2],
            "tau_curr_eq_x_N": tau_curr[0],
            "tau_curr_eq_y_N": tau_curr[1],
            "tau_curr_eq_n_Nm": tau_curr[2],
            "tau_env_true_x_N": tau_env[0],
            "tau_env_true_y_N": tau_env[1],
            "tau_env_true_n_Nm": tau_env[2],
            "tau_ekf_lumped_x_N": tau_lumped[0],
            "tau_ekf_lumped_y_N": tau_lumped[1],
            "tau_ekf_lumped_n_Nm": tau_lumped[2],
            # Sea state signals
            "wind_speed_mps": float(diag["wind_speed"][0]),
            "wind_dir_deg": float(diag["wind_dir_deg"][0]),
            "current_speed_mps": float(diag["current_speed"][0]),
            "current_dir_deg": float(diag["current_dir_deg"][0]),
            "wave_hs_m": float(diag["wave_hs"][0]),
            "wave_dir_deg": float(diag["wave_dir_deg"][0]),
        }
        for j in range(cfg.act_dim):
            row[f"n_actual_{j + 1}_rpm"] = float(n_act[j])
            row[f"n_command_{j + 1}_rpm"] = float(n_cmd[j])
            row[f"thrust_{j + 1}_N"] = float(thr_f[j])
        rows.append(row)

    df = pd.DataFrame(rows)

    # Segment summary (end error vs operator setpoint, mean error vs smooth reference)
    seg_rows = []
    for seg_id, grp in df.groupby("segment_id", sort=True):
        last = grp.iloc[-1]
        seg_rows.append(
            {
                "segment_id": int(seg_id),
                "target_x_m": float(last["x_sp_m"]),
                "target_y_m": float(last["y_sp_m"]),
                "target_psi_deg": float(last["psi_sp_deg"]),
                "end_x_true_m": float(last["x_true_m"]),
                "end_y_true_m": float(last["y_true_m"]),
                "end_psi_true_deg": float(last["psi_true_deg"]),
                "end_pos_err_m": float(last["sp_pos_err_true_m"]),
                "end_yaw_err_deg": float(last["sp_yaw_err_true_deg"]),
                "mean_pos_err_m": float(grp["pos_err_true_m"].mean()),
                "mean_yaw_err_deg": float(grp["yaw_err_true_deg"].mean()),
            }
        )
    seg_df = pd.DataFrame(seg_rows)

    # Compute EKF accuracy metrics
    raw_pos_err = np.hypot(df["x_meas_m"] - df["x_true_m"], df["y_meas_m"] - df["y_true_m"])
    ekf_pos_err = np.hypot(df["x_ekf_m"] - df["x_true_m"], df["y_ekf_m"] - df["y_true_m"])
    raw_yaw_err = np.abs(np.rad2deg(ssa(df["psi_meas_rad"] - df["psi_true_rad"])))
    ekf_yaw_err = np.abs(np.rad2deg(ssa(df["psi_ekf_rad"] - df["psi_true_rad"])))
    ekf_vel_err = np.hypot(df["u_ekf_mps"] - df["u_true_mps"], df["v_ekf_mps"] - df["v_true_mps"])
    bias_force_err = np.hypot(
        df["bias_ekf_x_N"] - df["tau_env_true_x_N"],
        df["bias_ekf_y_N"] - df["tau_env_true_y_N"],
    ) / 1e3
    lumped_force_err = np.hypot(
        df["bias_ekf_x_N"] - df["tau_ekf_lumped_x_N"],
        df["bias_ekf_y_N"] - df["tau_ekf_lumped_y_N"],
    ) / 1e3
    rpm_util = np.mean(
        [np.abs(df[f"n_actual_{j + 1}_rpm"]) / n_max[j] for j in range(cfg.act_dim)], axis=0
    )

    metrics: dict[str, Any] = {
        "eval_reward": float(eval_reward),
        "mean_pos_err_m": float(df["pos_err_true_m"].mean()),
        "mean_yaw_err_deg": float(df["yaw_err_true_deg"].mean()),
        "max_end_pos_err_m": float(seg_df["end_pos_err_m"].max()),
        "max_end_yaw_err_deg": float(seg_df["end_yaw_err_deg"].max()),
        "final_pos_err_m": float(df["sp_pos_err_true_m"].iloc[-1]),
        "final_yaw_err_deg": float(df["sp_yaw_err_true_deg"].iloc[-1]),
        "raw_pos_rmse_m": float(np.sqrt(np.mean(raw_pos_err**2))),
        "ekf_pos_rmse_m": float(np.sqrt(np.mean(ekf_pos_err**2))),
        "raw_yaw_rmse_deg": float(np.sqrt(np.mean(raw_yaw_err**2))),
        "ekf_yaw_rmse_deg": float(np.sqrt(np.mean(ekf_yaw_err**2))),
        "ekf_vel_rmse_mps": float(np.sqrt(np.mean(ekf_vel_err**2))),
        "ekf_bias_force_rmse_kN": float(np.sqrt(np.mean(bias_force_err**2))),
        "ekf_lumped_dist_rmse_kN": float(np.sqrt(np.mean(lumped_force_err**2))),
        "mean_thruster_util_pct": float(100.0 * np.mean(rpm_util)),
    }

    if mode_key == "four_corner" and 5 in set(df["segment_id"]):
        seg5 = df[df["segment_id"] == 5]
        seg5_drift = np.hypot(
            seg5["x_true_m"] - seg5["x_sp_m"].iloc[0],
            seg5["y_true_m"] - seg5["y_sp_m"].iloc[0],
        )
        metrics["seg5_max_pos_drift_m"] = float(seg5_drift.max())
    if mode_key == "point_to_point":
        t_settle, settle_status, hold_s = _compute_settling_time(
            df["time_s"].to_numpy(),
            df["sp_pos_err_true_m"].to_numpy(),
            df["sp_yaw_err_true_deg"].to_numpy(),
            min_hold_time_s=min_hold_time_s,
        )
        metrics["settling_time_s"] = t_settle
        metrics["settling_status"] = settle_status
        metrics["settling_hold_time_s"] = hold_s

    # Formatted text report
    lines = [
        f"AlphaDP Evaluation Report | Algo: {agent.algo_name} | Mode: {mode_key}",
        f"Total Time: {total_steps * dt:.1f} s ({total_steps} steps @ dt={dt} s) | Seed: {seed}",
        f"Disturbance Enabled: {cfg.disturbance.enabled} (Wind={cfg.disturbance.wind_speed:.1f} m/s, "
        f"Wave Hs={cfg.disturbance.wave_hs:.1f} m, Current={cfg.disturbance.current_speed:.2f} m/s)",
        f"EKF Enabled: {cfg.ekf.enabled} (Wave Filtering={cfg.ekf.wave_filtering})",
        f"Reference Model Enabled: {cfg.reference_model.enabled} "
        f"(wn=({ref_model.wn_xy:.3f}, {ref_model.wn_psi:.3f}) rad/s, "
        f"v_max=({ref_model.v_max_xy:.2f} m/s, {np.rad2deg(ref_model.v_max_psi):.1f} deg/s))",
        "",
        "Key Metrics:",
        f"  Eval Reward           : {metrics['eval_reward']:.2f}",
        f"  Mean Tracking Err(ref): {metrics['mean_pos_err_m']:.3f} m / {metrics['mean_yaw_err_deg']:.3f} deg",
        f"  Max End Setpoint Err  : {metrics['max_end_pos_err_m']:.3f} m / {metrics['max_end_yaw_err_deg']:.3f} deg",
        f"  Final Setpoint Err    : {metrics['final_pos_err_m']:.3f} m / {metrics['final_yaw_err_deg']:.3f} deg",
        f"  EKF Pos RMSE (vs Raw) : {metrics['ekf_pos_rmse_m']:.3f} m (raw {metrics['raw_pos_rmse_m']:.3f} m)",
        f"  EKF Yaw RMSE (vs Raw) : {metrics['ekf_yaw_rmse_deg']:.3f} deg (raw {metrics['raw_yaw_rmse_deg']:.3f} deg)",
        f"  EKF Vel RMSE          : {metrics['ekf_vel_rmse_mps']:.4f} m/s",
        f"  EKF Bias RMSE(Env/Lmp): {metrics['ekf_bias_force_rmse_kN']:.1f} kN / {metrics['ekf_lumped_dist_rmse_kN']:.1f} kN",
        f"  Mean Thruster Util.   : {metrics['mean_thruster_util_pct']:.1f} %",
    ]
    if "settling_time_s" in metrics:
        lines.append(
            f"  Settling (0.5m/2°,>={min_hold_time_s:.0f}s): {metrics['settling_time_s']} "
            f"[{metrics['settling_status']}, hold={metrics['settling_hold_time_s']:.1f} s]"
        )
    if "seg5_max_pos_drift_m" in metrics:
        lines.append(f"  Seg-5 Max Pos Drift   : {metrics['seg5_max_pos_drift_m']:.3f} m")
    lines.append("")
    lines.append("Per-Segment Summary:")
    lines.append(seg_df.to_string(index=False))
    report_text = "\n".join(lines) + "\n"

    # Persistence
    out_dir: Path | None = Path(save_dir) if save_dir is not None else None
    saved_files: list[Path] = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sig_path = out_dir / "signals.csv"
        seg_path = out_dir / "segment_summary.csv"
        sum_path = out_dir / "summary.json"
        rep_path = out_dir / "report.txt"

        df.to_csv(sig_path, index=False, encoding="utf-8-sig")
        seg_df.to_csv(seg_path, index=False, encoding="utf-8-sig")
        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "algo": agent.algo_name,
                    "mode": mode_key,
                    "seed": int(seed),
                    "total_steps": int(total_steps),
                    "metrics": metrics,
                    "env_config": cfg.to_dict(),
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        with open(rep_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        saved_files.extend([sig_path, seg_path, sum_path, rep_path])

    if (save_plots and out_dir is not None) or show_plots:
        plot_title = f"{agent.algo_name} — {mode_key.replace('_', ' ').title()}"
        slug = f"{agent.algo_name.lower()}_{mode_key}"
        saved_files.extend(
            plot_eval_report(
                df,
                save_dir=out_dir if save_plots else None,
                title=plot_title,
                slug=slug,
                thruster_config=cfg.thrusters,
                show=show_plots,
            )
        )
        if animate and (out_dir is not None or show_plots):
            saved_files.extend(
                animate_trajectory(
                    df,
                    save_dir=out_dir if save_plots else None,
                    title=plot_title,
                    slug=slug,
                    show=show_plots,
                )
            )

    if verbose:
        print(report_text)
        if out_dir is not None:
            print(f"Saved {len(saved_files)} evaluation artifacts to: {out_dir}")

    return EvalResult(
        mode=mode_key,
        algo=agent.algo_name,
        signals=df,
        segment_summary=seg_df,
        metrics=metrics,
        save_dir=out_dir,
        saved_files=saved_files,
    )
