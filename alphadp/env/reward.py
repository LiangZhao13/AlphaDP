# -*- coding: utf-8 -*-
"""Reward shaping interface and default reward function."""

import numpy as np


class BaseReward:
    """Base class for custom reward functions."""

    def reset(self):
        pass

    def compute(self, data):
        raise NotImplementedError


class DefaultDPReward(BaseReward):
    """Default position-heading-prioritized energy-aware reward."""

    def __init__(self, config=None):
        config = {} if config is None else config
        self.weights = config.get("weights", {})
        self.enabled_terms = config.get("enabled_terms", {})
        self.bonus = config.get("bonus", {})
        self.energy_weight = np.array(config.get("energy_weight", [1, 1, 1, 1, 10, 10]), dtype=np.float64)

    def _w(self, name, default):
        return float(self.weights.get(name, default))

    def _enabled(self, name, default=True):
        return bool(self.enabled_terms.get(name, default))

    def compute(self, data):
        e_body = data["e_body"]
        nu = data["nu"]
        rpm_norm = data["rpm_norm"]
        delta_u = data["delta_u"]
        path_reward = data["path_reward"]
        pos_err = data["pos_err"]
        yaw_err = data["yaw_err"]
        speed_norm = data["speed_norm"]

        pos_cost = np.abs(e_body[0]) + np.abs(e_body[1])
        yaw_cost = np.abs(e_body[2])
        vel_cost = np.abs(nu[0]) + np.abs(nu[1]) + np.abs(nu[2])
        rpm_cost = np.sum(np.abs(rpm_norm))
        smooth_cost = np.sum(np.abs(delta_u))
        energy_cost = np.sum(self.energy_weight * np.abs(rpm_norm) ** 3) / np.sum(self.energy_weight)

        reward = 0.0
        if self._enabled("position", True):
            reward -= self._w("position", 6.0) * pos_cost
        if self._enabled("heading", True):
            reward -= self._w("heading", 24.0) * yaw_cost
        if self._enabled("velocity", True):
            reward -= self._w("velocity", 0.2) * vel_cost
        if self._enabled("rpm", True):
            reward -= self._w("rpm", 0.02) * rpm_cost
        if self._enabled("smoothness", True):
            reward -= self._w("smoothness", 0.01) * smooth_cost
        if self._enabled("energy", True):
            reward -= self._w("energy", 2.0) * energy_cost
        if self._enabled("progress", True):
            reward += self._w("progress", 2.0) * path_reward

        if self._enabled("near_target_bonus", True):
            if pos_err < self.bonus.get("near_pos_thresh", 0.5) and yaw_err < np.deg2rad(self.bonus.get("near_yaw_thresh_deg", 5.0)):
                reward += float(self.bonus.get("near_target", 5.0))

        if self._enabled("station_keeping_bonus", True):
            if (
                pos_err < self.bonus.get("station_pos_thresh", 0.2)
                and yaw_err < np.deg2rad(self.bonus.get("station_yaw_thresh_deg", 2.0))
                and speed_norm < self.bonus.get("station_speed_thresh", 0.05)
            ):
                reward += float(self.bonus.get("station_keeping", 10.0))

        terms = {
            "pos_cost": pos_cost,
            "yaw_cost": yaw_cost,
            "vel_cost": vel_cost,
            "rpm_cost": rpm_cost,
            "smooth_cost": smooth_cost,
            "energy_cost": energy_cost,
            "energy_penalty": self._w("energy", 2.0) * energy_cost,
            "path_reward": path_reward,
        }
        return float(reward), terms
