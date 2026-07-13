# -*- coding: utf-8 -*-
"""Gymnasium-compatible AlphaDP environment."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .utils import Rzyx, ssa, deg2rad_list
from .vessel import SupplyVessel
from .thruster import ThrusterSystem
from .disturbance import EnvironmentalDisturbance
from .reward import DefaultDPReward
from .success import SuccessChecker


class DPDirectRLEnv(gym.Env):
    """Direct six-thruster DRL environment for vessel dynamic positioning."""

    metadata = {"render_modes": []}

    def __init__(self, config=None, reward_fn=None, train_mode=True):
        super().__init__()
        self.config = {} if config is None else config
        env_cfg = self.config.get("env", {})
        self.task_cfg = self.config.get("task", {})
        self.disturbance_cfg = self.config.get("disturbance", {})
        self.current_cfg = self.config.get("current", {})

        self.h = float(env_cfg.get("dt", 0.1))
        self.episode_steps = int(env_cfg.get("episode_steps", 1200))
        self.train_mode = train_mode

        self.vessel = SupplyVessel(self.config.get("vessel", {}))
        self.thrusters = ThrusterSystem(self.config.get("thruster", {}), vessel_L=self.vessel.L)
        self.env_disturbance = EnvironmentalDisturbance(self.disturbance_cfg, vessel_L=self.vessel.L)
        self.reward_fn = reward_fn if reward_fn is not None else DefaultDPReward(self.config.get("reward", {}))
        self.success_checker = SuccessChecker(self.config.get("success", {}))

        self.action_dim = 6
        self.obs_dim = 18
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)
        obs_high = np.array([
            1e3, 1e3, np.pi,
            20.0, 20.0, 5.0,
            1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
            5.0, 5.0,
            10.0, 10.0,
            2.0, 2.0,
        ], dtype=np.float32)
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)

        self.eta = None
        self.nu = None
        self.n_prop = None
        self.prev_action = None
        self.eta_ref = None
        self.Vc = None
        self.betaVc = None
        self.step_count = 0
        self.last_eta_meas = None
        self.prev_global_dist = None

    def _get_measurement(self):
        noise_cfg = self.config.get("measurement_noise", {})
        eta_meas = self.eta.copy()
        eta_meas[0] += float(noise_cfg.get("x_std", 0.01)) * self.np_random.standard_normal()
        eta_meas[1] += float(noise_cfg.get("y_std", 0.01)) * self.np_random.standard_normal()
        eta_meas[2] += float(noise_cfg.get("psi_std", 0.0001)) * self.np_random.standard_normal()
        eta_meas[2] = ssa(eta_meas[2])
        return eta_meas

    def _get_current_body(self):
        u_c = self.Vc * np.cos(self.betaVc - self.eta[2])
        v_c = self.Vc * np.sin(self.betaVc - self.eta[2])
        return np.array([u_c, v_c, 0.0], dtype=np.float64)

    def _get_body_error(self, eta_meas):
        dx = self.eta_ref[0] - eta_meas[0]
        dy = self.eta_ref[1] - eta_meas[1]
        e_psi = ssa(self.eta_ref[2] - eta_meas[2])
        psi = eta_meas[2]
        c, s = np.cos(psi), np.sin(psi)
        ex_b = c * dx + s * dy
        ey_b = -s * dx + c * dy
        return np.array([ex_b, ey_b, e_psi], dtype=np.float64)

    def _get_obs(self):
        eta_meas = self._get_measurement()
        self.last_eta_meas = eta_meas.copy()
        e_body = self._get_body_error(eta_meas)
        current_body = self._get_current_body()
        env_obs = self.env_disturbance.get_env_obs(eta=self.eta, nu=self.nu)
        return np.concatenate([
            e_body,
            self.nu,
            self.n_prop / self.thrusters.n_max,
            current_body[:2],
            env_obs,
        ]).astype(np.float32)

    def _sample_training_reference(self):
        x_ref = self.np_random.uniform(*self.task_cfg.get("x_ref_range", [-5.0, 5.0]))
        y_ref = self.np_random.uniform(*self.task_cfg.get("y_ref_range", [-5.0, 5.0]))
        psi_ref = np.deg2rad(self.np_random.uniform(*self.task_cfg.get("psi_ref_range_deg", [-90.0, 90.0])))
        return np.array([x_ref, y_ref, psi_ref], dtype=np.float64)

    def _sample_training_initial_state(self):
        x0 = self.np_random.uniform(*self.task_cfg.get("x0_range", [-8.0, 8.0]))
        y0 = self.np_random.uniform(*self.task_cfg.get("y0_range", [-8.0, 8.0]))
        psi0 = np.deg2rad(self.np_random.uniform(*self.task_cfg.get("psi0_range_deg", [-60.0, 60.0])))
        return np.array([x0, y0, psi0], dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = {} if options is None else options

        if "eta_ref" in options:
            self.eta_ref = deg2rad_list(options["eta_ref"]) if options.get("angles_in_deg", True) else np.array(options["eta_ref"], dtype=np.float64)
        elif self.train_mode and self.task_cfg.get("random_target", True):
            self.eta_ref = self._sample_training_reference()
        else:
            self.eta_ref = deg2rad_list(self.task_cfg.get("eval_eta_ref", [0.0, 5.0, 50.0]))

        if "eta0" in options:
            self.eta = deg2rad_list(options["eta0"]) if options.get("angles_in_deg", True) else np.array(options["eta0"], dtype=np.float64)
        elif self.train_mode and self.task_cfg.get("random_initial_state", True):
            self.eta = self._sample_training_initial_state()
        else:
            self.eta = deg2rad_list(self.task_cfg.get("eval_eta0", [0.0, 0.0, 0.0]))

        self.nu = np.array(options.get("nu0", self.task_cfg.get("nu0", [0.0, 0.0, 0.0])), dtype=np.float64)
        self.n_prop = np.array(options.get("n0", [0.0] * 6), dtype=np.float64)

        if "Vc" in options:
            self.Vc = float(options["Vc"])
        elif self.train_mode:
            self.Vc = self.np_random.uniform(*self.current_cfg.get("Vc_range", [0.0, 0.8]))
        else:
            self.Vc = float(self.current_cfg.get("eval_Vc", 0.5))

        if "betaVc" in options:
            self.betaVc = float(options["betaVc"])
        elif "betaVc_deg" in options:
            self.betaVc = np.deg2rad(float(options["betaVc_deg"]))
        elif self.train_mode:
            self.betaVc = np.deg2rad(self.np_random.uniform(*self.current_cfg.get("betaVc_range_deg", [-180.0, 180.0])))
        else:
            self.betaVc = np.deg2rad(float(self.current_cfg.get("eval_betaVc_deg", 20.0)))

        self.env_disturbance.reset(self.np_random, self.train_mode, options, self.disturbance_cfg)
        self.prev_action = np.zeros(6, dtype=np.float64)
        self.step_count = 0
        self.success_checker.reset()
        self.reward_fn.reset()
        self.prev_global_dist = np.linalg.norm(self.eta_ref[:2] - self.eta[:2])

        obs = self._get_obs()
        info = {
            "eta_ref": self.eta_ref.copy(),
            "Vc": self.Vc,
            "betaVc": self.betaVc,
            "wind_speed": self.env_disturbance.wind_speed,
            "wind_dir": self.env_disturbance.wind_dir,
            "Hs": self.env_disturbance.Hs,
            "Tp": self.env_disturbance.Tp,
            "wave_dir": self.env_disturbance.wave_dir,
            "env_obs": self.env_disturbance.get_env_obs(self.eta, self.nu).copy(),
        }
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        action = np.clip(action, -1.0, 1.0)
        n_c = action * self.thrusters.n_max

        self.n_prop = self.thrusters.saturate(self.n_prop)
        current_body = self._get_current_body()
        nu_r = self.nu - current_body
        tau_thruster = self.thrusters.get_force(self.n_prop)
        sim_time = self.step_count * self.h
        tau_env, env_info = self.env_disturbance.step(self.eta, self.nu, sim_time, self.h, self.np_random)
        tau_actual = tau_thruster + tau_env

        xdot = self.vessel.get_derivatives(self.eta, nu_r, tau_actual)
        ndot = (n_c - self.n_prop) / self.thrusters.T_n
        self.nu = self.nu + self.h * xdot[3:6]
        R_mat = Rzyx(0.0, 0.0, self.eta[2])
        self.eta = self.eta + self.h * (R_mat @ self.nu)
        self.eta[2] = ssa(self.eta[2])
        self.n_prop = self.thrusters.saturate(self.n_prop + self.h * ndot)

        self.step_count += 1
        obs = self._get_obs()
        e_body = obs[0:3].astype(np.float64)
        rpm_norm = self.n_prop / self.thrusters.n_max
        delta_u = action - self.prev_action
        global_dist = np.linalg.norm(self.eta_ref[:2] - self.eta[:2])
        path_reward = self.prev_global_dist - global_dist
        pos_err = np.linalg.norm(e_body[:2])
        yaw_err = abs(e_body[2])
        speed_norm = np.linalg.norm(self.nu)

        reward_data = {
            "e_body": e_body,
            "eta": self.eta.copy(),
            "eta_ref": self.eta_ref.copy(),
            "nu": self.nu.copy(),
            "action": action.copy(),
            "prev_action": self.prev_action.copy(),
            "n_prop": self.n_prop.copy(),
            "rpm_norm": rpm_norm.copy(),
            "delta_u": delta_u.copy(),
            "pos_err": pos_err,
            "yaw_err": yaw_err,
            "speed_norm": speed_norm,
            "global_dist": global_dist,
            "path_reward": path_reward,
            "tau_env": tau_env.copy(),
            "tau_wind": env_info["tau_wind"].copy(),
            "tau_wave": env_info["tau_wave"].copy(),
            "step_count": self.step_count,
        }
        reward, reward_terms = self.reward_fn.compute(reward_data)

        terminated = False
        truncated = False
        is_success, success_steps = self.success_checker.check(pos_err, yaw_err, speed_norm)
        if is_success:
            reward += self.success_checker.success_bonus
            if self.success_checker.terminate_on_success:
                terminated = True

        diverged = np.any(np.isnan(obs)) or np.linalg.norm(self.eta[:2] - self.eta_ref[:2]) > 120.0 or speed_norm > 8.0
        if diverged:
            reward -= 100.0
            terminated = True

        if self.step_count >= self.episode_steps:
            truncated = True

        self.prev_action = action.copy()
        self.prev_global_dist = global_dist

        info = {
            "eta_ref": self.eta_ref.copy(),
            "eta": self.eta.copy(),
            "eta_meas": self.last_eta_meas.copy(),
            "nu": self.nu.copy(),
            "n_c": n_c.copy(),
            "n_prop": self.n_prop.copy(),
            "tau_actual": tau_actual.copy(),
            "tau_thruster": tau_thruster.copy(),
            "tau_env": tau_env.copy(),
            "tau_wind": env_info["tau_wind"].copy(),
            "tau_wave": env_info["tau_wave"].copy(),
            "wind_body_obs": env_info["wind_body_obs"].copy(),
            "wave_body_obs": env_info["wave_body_obs"].copy(),
            "pos_err": pos_err,
            "yaw_err_deg": np.rad2deg(yaw_err),
            "speed_norm": speed_norm,
            "success_steps": success_steps,
            "is_success": is_success,
            "global_dist": global_dist,
            "path_reward": path_reward,
            "wind_speed": env_info["wind_speed"],
            "wind_dir": env_info["wind_dir"],
            "Hs": env_info["Hs"],
            "Tp": env_info["Tp"],
            "wave_dir": env_info["wave_dir"],
            "wave_q_lpf": env_info["wave_q_lpf"],
            **reward_terms,
        }
        return obs, float(reward), terminated, truncated, info
