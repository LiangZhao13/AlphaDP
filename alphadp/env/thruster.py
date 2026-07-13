# -*- coding: utf-8 -*-
"""Encapsulated six-thruster actuation system."""

import numpy as np


class ThrusterSystem:
    """Six-thruster system with saturation and |n|n force mapping."""

    def __init__(self, config=None, vessel_L=76.2):
        config = {} if config is None else config
        self.L = float(config.get("L", vessel_L))
        self.T_n = float(config.get("T_n", 1.0))
        self.n_max = np.array(config.get("n_max", [250, 250, 250, 250, 160, 160]), dtype=np.float64)
        self.K_thr = np.diag(np.array(config.get("K_thr_diag", [3.2, 3.2, 3.2, 3.2, 31.2, 31.2]), dtype=np.float64))
        self.W = np.diag(np.ones(6, dtype=np.float64))
        self.types = config.get("types", ["T", "T", "T", "T", "M", "M"])
        self.lx = config.get("lx", [30, 22, -22, -30, -self.L / 2, -self.L / 2])
        self.ly = config.get("ly", [0, 0, 0, 0, 8, -8])
        self.T_matrix = self._compute_config_matrix()

    def _compute_config_matrix(self):
        m = len(self.types)
        T_thr = np.zeros((3, m), dtype=np.float64)
        for i, val in enumerate(self.types):
            if val == "M":
                T_thr[:, i] = [1, 0, -self.ly[i]]
            elif val == "T":
                T_thr[:, i] = [0, 1, self.lx[i]]
            else:
                az = float(val)
                T_thr[:, i] = [
                    np.cos(az),
                    np.sin(az),
                    self.lx[i] * np.sin(az) - self.ly[i] * np.cos(az),
                ]
        return T_thr

    def saturate(self, n_prop):
        n_prop_sat = np.array(n_prop, dtype=np.float64).copy()
        over = np.abs(n_prop_sat) > self.n_max
        n_prop_sat[over] = np.sign(n_prop_sat[over]) * self.n_max[over]
        return n_prop_sat

    def get_force(self, n_prop):
        u_thr = (np.abs(n_prop) * n_prop).reshape(-1, 1)
        return (self.T_matrix @ self.K_thr @ u_thr).flatten()
