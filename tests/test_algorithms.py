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


def test_last_checkpoint_metrics_and_small_batch_ppo(tmp_path: Path):
    import torch

    cfg = alphadp.EnvConfig(disturbance=alphadp.DisturbanceConfig.moderate(), ekf=alphadp.EKFConfig(enabled=True))
    out_dir = tmp_path / "ppo_small"
    # Small rollout (num_envs=1, rollout_steps=8) must still perform updates without skipping
    agent = alphadp.PPOAgent(obs_dim=cfg.obs_dim, act_dim=cfg.act_dim, device="cpu")
    before = [p.detach().clone() for p in agent.actor_params]
    losses = agent.update(
        torch.zeros((8, cfg.obs_dim)),
        torch.zeros((8, cfg.act_dim)),
        torch.zeros(8),
        torch.linspace(-1.0, 1.0, 8),
        torch.zeros(8),
    )
    assert losses["n_updates"] > 0
    assert any(not torch.equal(b, p.detach()) for b, p in zip(before, agent.actor_params))

    # Validation rejects num_envs * rollout_steps < 2
    with pytest.raises(ValueError):
        alphadp.train(algo="PPO", env_config=cfg, num_envs=1, rollout_steps=1, total_steps=10, save_dir=out_dir / "bad", verbose=False)

    # last_model.pt stores final evaluation metrics (matching last eval_history row), not best_metrics
    res = alphadp.train(
        algo="PPO",
        env_config=cfg,
        total_steps=128,
        num_envs=2,
        rollout_steps=32,
        eval_every_steps=64,
        save_dir=out_dir,
        verbose=False,
    )
    _, last_meta = alphadp.load_checkpoint(res.last_model_path, device="cpu")
    last_row = res.eval_history.iloc[-1]
    assert last_meta["last_eval_step"] == int(last_row["global_step"])
    assert abs(last_meta["eval_metrics"]["eval_reward"] - float(last_row["eval_reward"])) < 1e-6
    assert abs(last_meta["best_eval_reward"] - res.best_eval_reward) < 1e-6
    assert "best_eval_metrics" in last_meta


def test_offpolicy_fractional_grad_ratio(tmp_path: Path):
    # With num_envs=1 and gradient_steps_per_step=0.25, 40 post-warmup steps => ~10 updates (not 40!)
    cfg = alphadp.EnvConfig(disturbance=alphadp.DisturbanceConfig.calm(), ekf=alphadp.EKFConfig(enabled=False))
    agent = alphadp.create_agent("DDPG", obs_dim=cfg.obs_dim, act_dim=cfg.act_dim, device="cpu", learning_starts=10, batch_size=8, buffer_size=500)
    calls = 0
    orig_update = agent.update

    def _counting_update(buf):
        nonlocal calls
        calls += 1
        return orig_update(buf)

    agent.update = _counting_update  # type: ignore[method-assign]
    alphadp.train(
        algo=agent,
        env_config=cfg,
        num_envs=1,
        total_steps=50,
        eval_every_steps=50,
        gradient_steps_per_step=0.25,
        save_dir=tmp_path / "ddpg_frac",
        verbose=False,
    )
    assert 9 <= calls <= 12, f"Expected ~10 fractional updates, got {calls}"

