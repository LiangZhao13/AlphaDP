"""Standard Gymnasium single-vessel DP environment."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from alphadp.config import DisturbanceConfig, EKFConfig, EnvConfig, ThrusterConfig, VesselConfig
from alphadp.envs.vec_dp_env import VecDPEnv
from alphadp.physics.math_utils import ssa
from alphadp.physics.vessel import BaseVessel


def _resolve_disturbance(disturbance: DisturbanceConfig | str | None) -> DisturbanceConfig | None:
    if disturbance is None:
        return None
    if isinstance(disturbance, DisturbanceConfig):
        return DisturbanceConfig.from_dict(disturbance.to_dict())
    key = disturbance.strip().lower()
    if key == "calm":
        return DisturbanceConfig.calm()
    if key == "moderate":
        return DisturbanceConfig.moderate()
    if key == "rough":
        return DisturbanceConfig.rough()
    if key in ("training_random", "random", "default"):
        return DisturbanceConfig.training_random()
    raise ValueError(
        f"Unknown disturbance preset '{disturbance}'. Use 'calm', 'moderate', 'rough', or 'training_random'."
    )


def _resolve_ekf(ekf: EKFConfig | bool | None) -> EKFConfig | None:
    if ekf is None:
        return None
    if isinstance(ekf, bool):
        return EKFConfig(enabled=ekf, wave_filtering=ekf)
    return EKFConfig.from_dict(ekf.to_dict())


class DPEnv(gym.Env):
    """Gymnasium-compatible single-vessel end-to-end DP environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: EnvConfig | None = None,
        seed: int = 42,
        reward_fn=None,
        disturbance: DisturbanceConfig | str | None = None,
        ekf: EKFConfig | bool | None = None,
        vessel: BaseVessel | None = None,
        thrusters: ThrusterConfig | None = None,
    ):
        super().__init__()
        cfg = EnvConfig.from_dict(config.to_dict()) if config is not None else EnvConfig()
        dist_cfg = _resolve_disturbance(disturbance)
        if dist_cfg is not None:
            cfg.disturbance = dist_cfg
        ekf_cfg = _resolve_ekf(ekf)
        if ekf_cfg is not None:
            cfg.ekf = ekf_cfg
        if thrusters is not None:
            cfg.thrusters = ThrusterConfig.from_dict(thrusters.to_dict())
        if vessel is not None and isinstance(getattr(vessel, "config", None), VesselConfig):
            cfg.vessel = VesselConfig.from_dict(vessel.config.to_dict())

        self.config = cfg
        self.reward_fn = reward_fn
        self.vessel = vessel
        self._vec = VecDPEnv(
            config=self.config, num_envs=1, seed=seed, reward_fn=reward_fn, vessel=vessel
        )

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(self.config.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.config.act_dim,), dtype=np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        obs = self._vec.reset(seed=seed)[0]
        info = {
            "eta_true": self._vec.sim.eta[0].copy(),
            "eta_ref": self._vec.eta_ref[0].copy(),
            "eta_sp": self._vec.eta_sp[0].copy(),
        }
        return obs, info

    def step(self, action: np.ndarray):
        act = np.asarray(action, dtype=np.float32).reshape(1, -1)
        obs_next, reward, terminated, truncated, vec_info = self._vec.step(act)
        term = bool(terminated[0])
        trunc = bool(truncated[0])

        if term or trunc:
            obs_out = vec_info["final_obs"][0].copy()
            info = {
                "final_obs": obs_out,
                "episode_return": float(vec_info["episode_returns"][0]),
            }
        else:
            obs_out = obs_next[0]
            eta_t = self._vec.sim.eta[0].copy()
            eta_ref = self._vec.eta_ref[0].copy()
            eta_est, _, _ = self._vec.sim.get_feedback()
            info = {
                "pos_err_m": float(np.linalg.norm(eta_ref[:2] - eta_t[:2])),
                "yaw_err_deg": float(abs(np.rad2deg(ssa(eta_ref[2] - eta_t[2])))),
                "eta_true": eta_t,
                "eta_ekf": eta_est[0].copy(),
                "eta_ref": eta_ref,
                "eta_sp": self._vec.eta_sp[0].copy(),
            }
        return obs_out, float(reward[0]), term, trunc, info
