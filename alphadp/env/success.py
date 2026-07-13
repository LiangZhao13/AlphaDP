# -*- coding: utf-8 -*-
"""Success condition checker for staged training and evaluation."""

import numpy as np


class SuccessChecker:
    def __init__(self, config=None):
        config = {} if config is None else config
        self.pos_thresh = float(config.get("pos_thresh", 1.0))
        self.yaw_thresh = np.deg2rad(float(config.get("yaw_thresh_deg", 8.0)))
        self.speed_thresh = float(config.get("speed_thresh", 0.10))
        self.hold_steps = int(config.get("hold_steps", 30))
        self.terminate_on_success = bool(config.get("terminate_on_success", True))
        self.success_bonus = float(config.get("success_bonus", 1000.0))
        self.success_steps = 0

    def reset(self):
        self.success_steps = 0

    def check(self, pos_err, yaw_err, speed_norm):
        if pos_err < self.pos_thresh and yaw_err < self.yaw_thresh and speed_norm < self.speed_thresh:
            self.success_steps += 1
        else:
            self.success_steps = 0
        is_success = self.success_steps >= self.hold_steps
        return is_success, self.success_steps
