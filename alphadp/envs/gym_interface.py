"""High-level Gymnasium factory helpers and VectorEnv wrapper for custom DRL algorithms."""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.vector import VectorEnv
from gymnasium.vector.utils import batch_space

from alphadp.config import DisturbanceConfig, EKFConfig, EnvConfig, ThrusterConfig, VesselConfig
from alphadp.envs.dp_env import SupplyVesselDPEnv, _resolve_disturbance, _resolve_ekf
from alphadp.envs.reward import RewardBuilder, RewardContext
from alphadp.envs.vec_dp_env import VecSupplyVesselDPEnv
from alphadp.physics.vessel import BaseVessel

GYM_ENV_ID = "AlphaDP-v0"


class GymVecSupplyVesselDPEnv(VectorEnv):
    """Fast Gymnasium VectorEnv wrapper backed by batched NumPy `VecSupplyVesselDPEnv`.

    Follows standard Gymnasium vectorized API (`obs, info = envs.reset()`,
    `obs, rewards, terminated, truncated, info = envs.step(actions)`). On auto-reset,
    `info["final_obs"]` and `info["final_observation"]` carry the pre-reset terminal
    observations for accurate off-policy replay storage and truncation bootstrapping.
    """

    def __init__(
        self,
        num_envs: int = 16,
        config: EnvConfig | None = None,
        reward_fn: Callable[[RewardContext], Any] | RewardBuilder | None = None,
        seed: int = 42,
        vessel: BaseVessel | None = None,
    ):
        self.config = EnvConfig.from_dict(config.to_dict()) if config is not None else EnvConfig()
        self.reward_fn = reward_fn
        self.vessel = vessel
        self._vec = VecSupplyVesselDPEnv(
            config=self.config, num_envs=num_envs, seed=seed, reward_fn=reward_fn, vessel=vessel
        )

        self.num_envs = int(num_envs)
        self.single_observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(self.config.obs_dim,), dtype=np.float32
        )
        self.single_action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.config.act_dim,), dtype=np.float32
        )
        self.observation_space = batch_space(self.single_observation_space, n=self.num_envs)
        self.action_space = batch_space(self.single_action_space, n=self.num_envs)
        self.metadata = {"render_modes": []}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs = self._vec.reset(seed=seed)
        return obs, {}

    def step(self, actions: np.ndarray):
        obs_next, rewards, terminated, truncated, vec_info = self._vec.step(actions)
        info: dict[str, Any] = {
            "episode_returns": list(vec_info.get("episode_returns", [])),
        }
        if "done_idx" in vec_info:
            info["done_idx"] = vec_info["done_idx"]
            info["final_obs"] = vec_info["final_obs"]
            final_observation = np.empty(self.num_envs, dtype=object)
            for i, d_idx in enumerate(vec_info["done_idx"]):
                final_observation[int(d_idx)] = vec_info["final_obs"][i]
            info["final_observation"] = final_observation
        if "truncated_idx" in vec_info:
            info["truncated_idx"] = vec_info["truncated_idx"]
            info["truncated_final_obs"] = vec_info["truncated_final_obs"]
        return obs_next, rewards, terminated, truncated, info


def _build_env_config(
    env_config: EnvConfig | None = None,
    disturbance: DisturbanceConfig | str | None = "training_random",
    ekf: EKFConfig | bool | None = True,
    vessel: BaseVessel | None = None,
    thrusters: ThrusterConfig | None = None,
) -> EnvConfig:
    cfg = EnvConfig.from_dict(env_config.to_dict()) if env_config is not None else EnvConfig()
    if env_config is None or disturbance != "training_random":
        dist_cfg = _resolve_disturbance(disturbance)
        if dist_cfg is not None:
            cfg.disturbance = dist_cfg
    if env_config is None or ekf is not True:
        ekf_cfg = _resolve_ekf(ekf)
        if ekf_cfg is not None:
            cfg.ekf = ekf_cfg
    if thrusters is not None:
        cfg.thrusters = ThrusterConfig.from_dict(thrusters.to_dict())
    if vessel is not None and isinstance(getattr(vessel, "config", None), VesselConfig):
        cfg.vessel = VesselConfig.from_dict(vessel.config.to_dict())
    return cfg


def make_env(
    disturbance: DisturbanceConfig | str | None = "training_random",
    ekf: EKFConfig | bool | None = True,
    reward_fn: Callable[[RewardContext], Any] | RewardBuilder | None = None,
    env_config: EnvConfig | None = None,
    seed: int = 42,
    vessel: BaseVessel | None = None,
    thrusters: ThrusterConfig | None = None,
) -> SupplyVesselDPEnv:
    """Create a standard Gymnasium single-vessel AlphaDP environment."""
    cfg = _build_env_config(
        env_config=env_config,
        disturbance=disturbance,
        ekf=ekf,
        vessel=vessel,
        thrusters=thrusters,
    )
    return SupplyVesselDPEnv(config=cfg, seed=seed, reward_fn=reward_fn, vessel=vessel)


def make_vec_env(
    num_envs: int = 16,
    disturbance: DisturbanceConfig | str | None = "training_random",
    ekf: EKFConfig | bool | None = True,
    reward_fn: Callable[[RewardContext], Any] | RewardBuilder | None = None,
    env_config: EnvConfig | None = None,
    seed: int = 42,
    vessel: BaseVessel | None = None,
    thrusters: ThrusterConfig | None = None,
) -> GymVecSupplyVesselDPEnv:
    """Create a fast vectorized Gymnasium AlphaDP environment."""
    cfg = _build_env_config(
        env_config=env_config,
        disturbance=disturbance,
        ekf=ekf,
        vessel=vessel,
        thrusters=thrusters,
    )
    return GymVecSupplyVesselDPEnv(
        num_envs=num_envs, config=cfg, reward_fn=reward_fn, seed=seed, vessel=vessel
    )


def register_gym_envs() -> None:
    """Idempotently register `AlphaDP-v0` with Gymnasium."""
    if GYM_ENV_ID not in gym.envs.registry:
        gym.register(
            id=GYM_ENV_ID,
            entry_point="alphadp.envs.dp_env:SupplyVesselDPEnv",
        )
