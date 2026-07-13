# -*- coding: utf-8 -*-
"""Encapsulated 3-DOF supply vessel dynamics."""

import numpy as np


class SupplyVessel:
    """3-DOF vessel model with encapsulated mass and damping matrices."""

    def __init__(self, config=None):
        config = {} if config is None else config
        self.L = float(config.get("L", 76.2))
        self.g = float(config.get("g", 9.81))
        self.mass = float(config.get("mass", 6000e3))
        self._init_matrices()

    def _init_matrices(self):
        T = np.diag([1, 1, 1 / self.L])
        Tinv = np.diag([1, 1, self.L])

        Mbis = np.array([
            [1.1274, 0, 0],
            [0, 1.8902, -0.0744],
            [0, -0.0744, 0.1278]
        ], dtype=np.float64)

        Dbis = np.array([
            [0.0358, 0, 0],
            [0, 0.1183, -0.0124],
            [0, -0.0041, 0.0308]
        ], dtype=np.float64)

        self.M = self.mass * (Tinv @ Tinv) @ (T @ Mbis @ Tinv)
        self.D = self.mass * (Tinv @ Tinv) @ (np.sqrt(self.g / self.L) * T @ Dbis @ Tinv)
        self.Minv = np.linalg.inv(self.M)

    def get_derivatives(self, eta, nu_r, tau):
        """Return xdot for x=[eta, nu_r] under generalized force tau."""
        eta = eta.reshape(-1, 1)
        nu_r = nu_r.reshape(-1, 1)
        tau = tau.reshape(-1, 1)

        psi = eta[2, 0]
        R_yaw = np.array([
            [np.cos(psi), -np.sin(psi), 0],
            [np.sin(psi),  np.cos(psi), 0],
            [0,            0,           1]
        ], dtype=np.float64)

        A_top = np.hstack((np.zeros((3, 3)), R_yaw))
        A_bot = np.hstack((np.zeros((3, 3)), -self.Minv @ self.D))
        A = np.vstack((A_top, A_bot))
        B = np.vstack((np.zeros((3, 3)), self.Minv))
        x = np.vstack((eta, nu_r))
        return (A @ x + B @ tau).flatten()
