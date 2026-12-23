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
        "tau_wind_x_N", "tau_wave2_y_N", "tau_curr_eq_x_N",
        "n_actual_1_rpm", "n_command_4_rpm", "thrust_4_N",
    ):
        assert col in fc.signals.columns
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
