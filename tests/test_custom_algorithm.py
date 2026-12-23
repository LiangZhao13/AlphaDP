"""Tests for Gymnasium interface, algorithm registration, and universal PolicyAdapter."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn as nn
from gymnasium.utils.env_checker import check_env

import alphadp
from alphadp.algorithms import ALGORITHMS


def test_gym_make_and_check_env():
    env = gym.make("AlphaDP-v0")
    check_env(env.unwrapped, skip_render_check=True)
    obs, info = env.reset(seed=123)
    assert obs.shape == (env.observation_space.shape[0],)
    assert "eta_true" in info
    obs2, rew, term, trunc, info2 = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert obs2.shape == obs.shape
    assert np.isfinite(rew)
    env.close()


def test_make_env_and_make_vec_env():
    env = alphadp.make_env(disturbance="moderate", ekf=True, seed=7)
    obs, _ = env.reset(seed=7)
    assert obs.shape == (20,)
    env.close()

    vec = alphadp.make_vec_env(
        num_envs=4,
        env_config=alphadp.EnvConfig(max_control_steps=5),
        disturbance="calm",
        ekf=False,
        seed=7,
    )
    assert vec.num_envs == 4
    assert vec.single_observation_space.shape == (20,)
    assert vec.observation_space.shape == (4, 20)
    v_obs, _ = vec.reset(seed=7)
    assert v_obs.shape == (4, 20)

    for _ in range(4):
        v_obs, v_rew, v_term, v_trunc, v_info = vec.step(np.zeros((4, 4), dtype=np.float32))
        assert not np.any(v_trunc)
    v_obs, v_rew, v_term, v_trunc, v_info = vec.step(np.zeros((4, 4), dtype=np.float32))
    assert np.all(v_trunc)
    assert "final_obs" in v_info and "final_observation" in v_info
    assert v_info["final_obs"].shape == (4, 20)
    assert len(v_info["episode_returns"]) == 4
    vec.close()


def test_register_train_and_reload_custom_algorithm(tmp_path: Path):
    algo_key = "TEST_CUSTOM_PPO"
    assert algo_key not in ALGORITHMS

    @alphadp.register_algorithm(algo_key)
    class TestCustomPPO(alphadp.PPOAgent):
        pass

    try:
        assert algo_key in alphadp.list_algorithms()
        with pytest.raises(ValueError):
            alphadp.register_algorithm(algo_key, TestCustomPPO)
        with pytest.raises(TypeError):
            alphadp.register_algorithm("BAD_ALGO", object)  # type: ignore[arg-type]

        cfg = alphadp.EnvConfig(disturbance=alphadp.DisturbanceConfig.moderate(), ekf=alphadp.EKFConfig(enabled=True))
        res = alphadp.train(
            algo=algo_key,
            env_config=cfg,
            total_steps=2048,
            num_envs=8,
            rollout_steps=64,
            eval_every_steps=1024,
            save_dir=tmp_path / "custom_ppo",
            verbose=False,
        )
        assert res.best_model_path.exists()
        loaded = alphadp.load_model(res.best_model_path, device="cpu")
        assert loaded.algo_name == algo_key
        assert isinstance(loaded, TestCustomPPO)
    finally:
        ALGORITHMS.pop(algo_key, None)


def test_evaluate_accepts_callable_module_and_sb3_style():
    # 1. Plain Python callable
    zero_fn = lambda obs: np.zeros(4, dtype=np.float32)
    ev1 = alphadp.evaluate(zero_fn, mode="point_to_point", segment_time=3.0, save_plots=False, verbose=False)
    assert len(ev1.signals) == 30

    # 2. Raw PyTorch nn.Module
    net = nn.Sequential(nn.Linear(20, 16), nn.Tanh(), nn.Linear(16, 4), nn.Tanh())
    ev2 = alphadp.evaluate(net, mode="point_to_point", segment_time=3.0, save_plots=False, verbose=False)
    assert len(ev2.signals) == 30
    assert ev2.algo == "Sequential"

    # 3. SB3-style object with .predict(obs, deterministic=True) -> (action, state)
    class FakeSB3:
        def predict(self, obs, deterministic=True):
            return np.zeros(4, dtype=np.float32), None

    ev3 = alphadp.evaluate(FakeSB3(), mode="point_to_point", segment_time=3.0, save_plots=False, verbose=False)
    assert len(ev3.signals) == 30
    assert ev3.algo == "FakeSB3"

    # 4. wrap_policy returns BaseDPAlgorithm unchanged
    agent = alphadp.create_agent("PPO", obs_dim=20, act_dim=4, device="cpu")
    assert alphadp.wrap_policy(agent) is agent
