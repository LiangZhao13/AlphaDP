"""Evaluation interface tests for four-corner and point-to-point modes."""

from __future__ import annotations

from pathlib import Path

import alphadp


def test_evaluate_four_corner_and_point_to_point(tmp_path: Path):
    cfg = alphadp.EnvConfig(disturbance=alphadp.DisturbanceConfig.moderate(), ekf=alphadp.EKFConfig(enabled=True))
    agent = alphadp.create_agent("SAC", obs_dim=cfg.obs_dim, act_dim=cfg.act_dim, device="cpu")
    ckpt = tmp_path / "model.pt"
    agent.save(ckpt, metadata={"env_config": cfg.to_dict()})

    # Four-corner test
    fc_dir = tmp_path / "fc"
    fc = alphadp.evaluate(
        ckpt, mode="four_corner", segment_time=5.0, save_dir=fc_dir, save_plots=True, show_plots=False, verbose=False
    )
    assert fc.mode == "four_corner"
    assert len(fc.signals) == 6 * 50  # 6 segments * 5 s / 0.1 s
    assert (fc_dir / "signals.csv").exists()
    assert (fc_dir / "segment_summary.csv").exists()
    assert (fc_dir / "summary.json").exists()
    assert (fc_dir / "report.txt").exists()
    assert (fc_dir / "trajectory_sac_four_corner.png").exists()
    assert (fc_dir / "trajectory_sac_four_corner.svg").exists()
    assert (fc_dir / "tracking_and_thrusters.png").exists()
    assert (fc_dir / "ekf_diagnostics.png").exists()
    assert (fc_dir / "disturbances.png").exists()

    # Check key signal columns exist
    for col in (
        "x_true_m", "x_meas_m", "x_ekf_m", "u_ekf_mps", "bias_ekf_x_N",
        "tau_wind_x_N", "tau_wave2_y_N", "tau_curr_eq_x_N", "tau_ekf_lumped_x_N",
        "n_actual_1_rpm", "n_command_4_rpm", "thrust_4_N",
    ):
        assert col in fc.signals.columns
    assert "ekf_lumped_dist_rmse_kN" in fc.metrics
    assert "n_actual_5_rpm" not in fc.signals.columns

    # Point-to-point test with rough disturbance override
    p2p_dir = tmp_path / "p2p"
    p2p = alphadp.evaluate(
        ckpt,
        mode="point_to_point",
        target=[10.0, 5.0, 25.0],
        segment_time=8.0,
        disturbance="rough",
        save_dir=p2p_dir,
        save_plots=True,
        show_plots=False,
        verbose=False,
    )
    assert p2p.mode == "point_to_point"
    assert len(p2p.signals) == 80
    assert (p2p_dir / "signals.csv").exists()
    assert "settling_time_s" in p2p.metrics
    assert p2p.metrics["settling_status"] in ("settled", "insufficient_hold_time", "not_settled")
    assert "settling_hold_time_s" in p2p.metrics


def test_settling_time_hold_criterion():
    import numpy as np
    from alphadp.evaluation.evaluator import _compute_settling_time

    t = np.linspace(0.1, 80.0, 800)
    yaw_ok = np.zeros_like(t)

    # Enters tolerance at 75.8s -> only 4.2s hold (< 10s) => insufficient_hold_time
    pos_short = np.where(t >= 75.8, 0.2, 1.0)
    t_s, status, hold = _compute_settling_time(t, pos_short, yaw_ok, min_hold_time_s=10.0)
    assert t_s is None and status == "insufficient_hold_time" and 4.1 <= hold <= 4.3

    # Enters tolerance at 60.0s -> 20.0s hold (>= 10s) => settled
    pos_ok = np.where(t >= 60.0, 0.2, 1.0)
    t_s, status, hold = _compute_settling_time(t, pos_ok, yaw_ok, min_hold_time_s=10.0)
    assert t_s is not None and abs(t_s - 60.0) < 0.2 and status == "settled" and hold >= 19.9

    # Never stays inside at end => not_settled
    pos_fail = np.where(t >= 79.0, 0.8, 0.2)
    t_s, status, hold = _compute_settling_time(t, pos_fail, yaw_ok, min_hold_time_s=10.0)
    assert t_s is None and status == "not_settled" and hold == 0.0

