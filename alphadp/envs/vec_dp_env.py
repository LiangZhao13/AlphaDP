"""Vectorized end-to-end 4-thruster nonlinear MSS OSV DP environment."""

from __future__ import annotations

from typing import Callable

import numpy as np

from alphadp.config import EnvConfig
from alphadp.envs.observation import build_observation
from alphadp.envs.reward import RewardBuilder, RewardContext, compute_dp_reward
from alphadp.physics.math_utils import ssa
from alphadp.physics.reference_model import DPReferenceModel
from alphadp.physics.simulator import DPSimulator


class VecDPEnv:
    """Fast vectorized DP environment with disturbances, EKF observer, and auto-reset.

    On episode completion, captures `final_obs` BEFORE resetting so both on-policy
    truncation bootstrapping and off-policy ReplayBuffer transitions are exact.
    """

    def __init__(
        self,
        config: EnvConfig | None = None,
        num_envs: int = 16,
        seed: int = 42,
        reward_fn: Callable[[RewardContext], np.ndarray] | RewardBuilder | None = None,
    ):
        self.config = config if config is not None else EnvConfig()
        self.num_envs = int(num_envs)
        self.reward_fn = reward_fn
        self.max_steps = int(self.config.max_control_steps)
        self.action_repeat = int(self.config.action_repeat)
        self.obs_dim = self.config.obs_dim
        self.act_dim = self.config.act_dim
        self.rng = np.random.default_rng(seed)

        self.sim = DPSimulator(self.config, num_envs=self.num_envs, seed=seed)
        self.ref_model = DPReferenceModel(
            self.sim.vessel, self.sim.thrusters, config=self.config.reference_model, num_envs=self.num_envs
        )
        self.eta_sp = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.eta_ref = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.prev_action = np.zeros((self.num_envs, self.act_dim), dtype=np.float64)
        self.steps = np.zeros(self.num_envs, dtype=np.int32)
        self.ep_returns = np.zeros(self.num_envs, dtype=np.float64)

    def _reset_indices(self, idx: np.ndarray) -> None:
        n = len(idx)
        if n == 0:
            return

        psi_0 = self.rng.uniform(-np.pi, np.pi, size=n)
        eta_init = np.zeros((n, 3), dtype=np.float64)
        eta_init[:, 2] = psi_0

        dx_b = np.zeros(n, dtype=np.float64)
        dy_b = np.zeros(n, dtype=np.float64)
        dpsi = np.zeros(n, dtype=np.float64)

        p = self.rng.random(n)
        # 30% pure surge or sway step (+/- 1.5..10 m)
        m1 = p < 0.30
        if np.any(m1):
            k = int(np.sum(m1))
            is_surge = self.rng.random(k) < 0.5
            mag = self.rng.uniform(1.5, 10.0, size=k) * self.rng.choice([-1.0, 1.0], size=k)
            dx_b[m1] = np.where(is_surge, mag, 0.0)
            dy_b[m1] = np.where(is_surge, 0.0, mag)

        # 20% pure in-place yaw step (+/- 5..45 deg)
        m2 = (p >= 0.30) & (p < 0.50)
        if np.any(m2):
            k = int(np.sum(m2))
            dpsi[m2] = np.deg2rad(self.rng.uniform(5.0, 45.0, size=k)) * self.rng.choice([-1.0, 1.0], size=k)

        # 30% combined 2D translation + yaw
        m3 = (p >= 0.50) & (p < 0.80)
        if np.any(m3):
            k = int(np.sum(m3))
            dx_b[m3] = self.rng.uniform(-10.0, 10.0, size=k)
            dy_b[m3] = self.rng.uniform(-10.0, 10.0, size=k)
            dpsi[m3] = np.deg2rad(self.rng.uniform(-45.0, 45.0, size=k))

        # 20% fine station-keeping / disturbance recovery
        m4 = p >= 0.80
        if np.any(m4):
            k = int(np.sum(m4))
            dx_b[m4] = self.rng.uniform(-1.5, 1.5, size=k)
            dy_b[m4] = self.rng.uniform(-1.5, 1.5, size=k)
            dpsi[m4] = np.deg2rad(self.rng.uniform(-8.0, 8.0, size=k))

        cpsi = np.cos(psi_0)
        spsi = np.sin(psi_0)
        self.eta_sp[idx, 0] = eta_init[:, 0] + cpsi * dx_b - spsi * dy_b
        self.eta_sp[idx, 1] = eta_init[:, 1] + spsi * dx_b + cpsi * dy_b
        self.eta_sp[idx, 2] = ssa(psi_0 + dpsi)

        # 25% chance of non-zero initial velocity & thruster RPM
        has_init_motion = self.rng.random(n) < 0.25
        nu_init = np.zeros((n, 3), dtype=np.float64)
        n_init = np.zeros((n, self.act_dim), dtype=np.float64)
        if np.any(has_init_motion):
            k = int(np.sum(has_init_motion))
            nu_init[has_init_motion, 0] = self.rng.uniform(-0.3, 0.3, size=k)
            nu_init[has_init_motion, 1] = self.rng.uniform(-0.3, 0.3, size=k)
            nu_init[has_init_motion, 2] = self.rng.uniform(-0.02, 0.02, size=k)
            n_init[has_init_motion] = self.rng.uniform(-0.3, 0.3, size=(k, self.act_dim)) * self.sim.thrusters.n_max

        self.sim.reset(idx, eta_init=eta_init, nu_init=nu_init, n_init=n_init, add_noise=True)
        ref_init = eta_init if self.config.reference_model.enabled else self.eta_sp[idx]
        self.ref_model.reset(idx, eta_init=ref_init)
        self.eta_ref[idx] = self.ref_model.eta_d[idx]
        self.prev_action[idx] = 0.0
        self.steps[idx] = 0
        self.ep_returns[idx] = 0.0

    def _get_obs(self) -> np.ndarray:
        eta_est, nu_est, bias_est = self.sim.get_feedback()
        return build_observation(
            eta_est=eta_est,
            nu_est=nu_est,
            n_prop=self.sim.n_prop,
            prev_action=self.prev_action,
            eta_ref=self.ref_model.eta_d,
            n_max=self.sim.thrusters.n_max,
            bias_body_est=bias_est,
            include_bias=self.config.include_bias_in_obs,
            nu_ref=self.ref_model.nu_d_in_body(eta_est[:, 2]),
            include_ref_vel=self.config.include_ref_vel_in_obs,
        )

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sim.rng = np.random.default_rng(seed + 1)
        self._reset_indices(np.arange(self.num_envs))
        return self._get_obs()

    def step(self, action: np.ndarray):
        action_arr = np.asarray(action, dtype=np.float64)
        if action_arr.ndim == 1:
            action_arr = action_arr[None, :]

        eta_d_prev = self.ref_model.eta_d.copy()
        if self.reward_fn is None:
            d_prev = np.linalg.norm(eta_d_prev[:, :2] - self.sim.eta[:, :2], axis=-1)
            theta_prev = np.abs(ssa(eta_d_prev[:, 2] - self.sim.eta[:, 2]))
            eta_prev = None
        else:
            eta_prev = self.sim.eta.copy()

        ekf_enabled = self.config.ekf.enabled
        for sub in range(self.action_repeat):
            is_last = sub == self.action_repeat - 1
            self.ref_model.step(self.eta_sp, self.sim.dt)
            action_clipped, _ = self.sim.step(
                action_arr,
                add_noise=(is_last or ekf_enabled),
                update_ekf=ekf_enabled,
                return_diagnostics=False,
            )

        self.steps += 1
        self.eta_ref = self.ref_model.eta_d.copy()
        nu_d_curr = self.ref_model.nu_d_in_body(self.sim.eta[:, 2])
        d_curr = np.linalg.norm(self.eta_ref[:, :2] - self.sim.eta[:, :2], axis=-1)
        theta_curr = np.abs(ssa(self.eta_ref[:, 2] - self.sim.eta[:, 2]))

        if self.reward_fn is None:
            rewards = compute_dp_reward(
                d_prev=d_prev,
                theta_prev=theta_prev,
                d_curr=d_curr,
                theta_curr=theta_curr,
                nu=self.sim.nu,
                action=action_clipped,
                prev_action=self.prev_action,
                config=self.config.reward,
                include_progress=True,
                nu_ref=nu_d_curr,
            )
            term_penalty = self.config.reward.termination_penalty
        else:
            ctx = RewardContext.from_step(
                eta=self.sim.eta,
                eta_prev=eta_prev,
                eta_ref=self.eta_ref,
                nu=self.sim.nu,
                action=action_clipped,
                prev_action=self.prev_action,
                n_prop=self.sim.n_prop,
                n_max=self.sim.thrusters.n_max,
                tau_thr=self.sim.last_tau_thr,
                nu_ref=nu_d_curr,
                eta_ref_prev=eta_d_prev,
            )
            rewards = np.asarray(self.reward_fn(ctx), dtype=np.float64)
            term_penalty = (
                self.reward_fn.termination_penalty
                if isinstance(self.reward_fn, RewardBuilder)
                else self.config.reward.termination_penalty
            )
        self.prev_action = action_clipped.copy()

        v_lin = np.linalg.norm(self.sim.nu[:, :2], axis=-1)
        v_yaw = np.abs(self.sim.nu[:, 2])
        terminated = (
            (d_curr > self.config.max_dist_m)
            | (v_lin > self.config.max_lin_vel_mps)
            | (v_yaw > self.config.max_yaw_vel_radps)
        )
        rewards = np.where(terminated, rewards - term_penalty, rewards)
        truncated = (self.steps >= self.max_steps) & (~terminated)
        done = terminated | truncated

        self.ep_returns += rewards
        completed_returns = self.ep_returns[done].tolist()

        info: dict = {"episode_returns": completed_returns}
        if np.any(done):
            post_obs = self._get_obs()
            done_idx = np.where(done)[0]
            info["done_idx"] = done_idx
            info["final_obs"] = post_obs[done_idx].copy()
            if np.any(truncated):
                trunc_idx = np.where(truncated)[0]
                info["truncated_idx"] = trunc_idx
                info["truncated_final_obs"] = post_obs[trunc_idx].copy()
            self._reset_indices(done_idx)

        obs_next = self._get_obs()
        return obs_next, rewards.astype(np.float32), terminated, truncated, info
