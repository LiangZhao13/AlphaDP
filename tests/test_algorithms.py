"""Smoke & real-time persistence tests for all 5 RL algorithms."""

from __future__ import annotations

from pathlib import Path

import pytest

import alphadp


@pytest.mark.parametrize("algo", ["PPO", "TD3", "SAC", "DDPG", "TQC"])
def test_algorithm_train_save_reload(algo: str, tmp_path: Path):
    cfg = alphadp.EnvConfig(
        disturbance=alphadp.DisturbanceConfig.moderate(),
        ekf=alphadp.EKFConfig(enabled=True),
    )
    out_dir = tmp_path / algo.lower()
    algo_kwargs = {}
    if algo == "PPO":
        res = alphadp.train(
            algo=algo,
            env_config=cfg,
            total_steps=2048,
            num_envs=8,
            rollout_steps=64,
            eval_every_steps=1024,
            save_dir=out_dir,
            verbose=False,
        )
    else:
        algo_kwargs = {"learning_starts": 128, "batch_size": 64, "buffer_size": 5000}
        res = alphadp.train(
            algo=algo,
            env_config=cfg,
            total_steps=512,
            num_envs=4,
            eval_every_steps=256,
            algo_kwargs=algo_kwargs,
            save_dir=out_dir,
            verbose=False,
        )

    assert res.best_model_path.exists()
    assert res.last_model_path.exists()
    assert (out_dir / "config.json").exists()
    assert (out_dir / "training_history.csv").exists()
    assert (out_dir / "eval_history.csv").exists()
    assert (out_dir / "best_eval_data.csv").exists()
    assert (out_dir / "best_summary.json").exists()
    assert (out_dir / "training_curve.png").exists()

    # Verify safe reload and inference
    loaded = alphadp.load_model(res.best_model_path, device="cpu")
    assert loaded.algo_name == algo
    ev = alphadp.evaluate(loaded, mode="point_to_point", segment_time=5.0, save_plots=False, verbose=False)
    assert len(ev.signals) == 50
