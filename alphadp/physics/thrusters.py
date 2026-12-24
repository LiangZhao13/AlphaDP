"""Thruster allocation geometry, quadratic thrust mapping, and lag dynamics."""

from __future__ import annotations

import numpy as np

from alphadp.config import MSS_OSV_THRUSTER_SPEC, _ThrusterSpec


def compute_thruster_config_matrix(alpha_types, l_x, l_y) -> np.ndarray:
    """Compute 3 x m thruster configuration matrix T_thr."""
    m = len(alpha_types)
    T_thr = np.zeros((3, m), dtype=np.float64)
    for i in range(m):
        val = alpha_types[i]
        if val == "M":
            T_thr[:, i] = [1.0, 0.0, -float(l_y[i])]
        elif val == "T":
            T_thr[:, i] = [0.0, 1.0, float(l_x[i])]
        else:
            az = float(val)
            T_thr[:, i] = [
                np.cos(az),
                np.sin(az),
                float(l_x[i]) * np.sin(az) - float(l_y[i]) * np.cos(az),
            ]
    return T_thr


class ThrusterSystem:
    """Fixed 4-thruster MSS OSV actuator model with quadratic thrust and first-order lag."""

    def __init__(self) -> None:
        self._config: _ThrusterSpec = MSS_OSV_THRUSTER_SPEC
        self.m: int = self._config.num_thrusters
        self.n_max: np.ndarray = np.asarray(self._config.n_max, dtype=np.float64)
        self.k_diag: np.ndarray = np.asarray(self._config.k_thr, dtype=np.float64)
        self.K_thr: np.ndarray = np.diag(self.k_diag)
        self.t_n: float = float(self._config.t_n)
        self.T_thr: np.ndarray = compute_thruster_config_matrix(
            self._config.types, self._config.l_x, self._config.l_y
        )
        self.T_K: np.ndarray = self.T_thr @ self.K_thr
        for arr in (self.n_max, self.k_diag, self.K_thr, self.T_thr, self.T_K):
            arr.setflags(write=False)

    @property
    def config(self) -> _ThrusterSpec:
        return self._config

    def action_to_rpm(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map normalized action in [-1, 1] to commanded RPM."""
        action_clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return action_clipped, action_clipped * self.n_max

    def thrust_from_rpm(self, n_prop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute individual thrust forces [N] and generalized force tau [N, N, N*m]."""
        n_clipped = np.clip(n_prop, -self.n_max, self.n_max)
        n_sq = np.abs(n_clipped) * n_clipped
        forces = n_sq * self.k_diag
        tau = n_sq @ self.T_K.T
        return forces, tau

    def step_rpm(self, n_prop: np.ndarray, n_cmd: np.ndarray, dt: float) -> np.ndarray:
        """Advance thruster RPM by one Euler step with first-order lag T_n."""
        return np.clip(n_prop + dt * (n_cmd - n_prop) / self.t_n, -self.n_max, self.n_max)
