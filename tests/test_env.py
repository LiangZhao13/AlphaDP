"""Gymnasium environment & vectorized environment consistency tests."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from alphadp.config import DisturbanceConfig, EKFConfig, EnvConfig
from alphadp.envs import SupplyVesselDPEnv, VecSupplyVesselDPEnv


def test_gymnasium_check_env():
    cfg = EnvConfig(disturbance=DisturbanceConfig.moderate(), ekf=EKFConfig(enabled=True), max_control_steps=20)
    env = SupplyVesselDPEnv(config=cfg, seed=42)
    check_env(env, skip_render_check=True)


def test_vec_env_final_obs_on_truncation():
    cfg = EnvConfig(disturbance=DisturbanceConfig.moderate(), ekf=EKFConfig(enabled=True), max_control_steps=5)
    vec = VecSupplyVesselDPEnv(config=cfg, num_envs=4, seed=123)
    obs = vec.reset(seed=123)
    assert obs.shape == (4, cfg.obs_dim)

    for step in range(4):
        obs, rew, term, trunc, info = vec.step(np.zeros((4, cfg.act_dim)))
        assert not np.any(trunc)

    obs_after, rew, term, trunc, info = vec.step(np.zeros((4, cfg.act_dim)))
    assert np.all(trunc)
    assert "done_idx" in info and "final_obs" in info and "truncated_final_obs" in info
    assert info["final_obs"].shape == (4, cfg.obs_dim)
    assert len(info["episode_returns"]) == 4
    # Auto-reset observation should differ from final_obs of previous episode
    assert not np.allclose(info["final_obs"], obs_after)
