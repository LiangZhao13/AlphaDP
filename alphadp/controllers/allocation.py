"""Bounded weighted least-squares thrust allocator for arbitrary thruster layouts."""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

from alphadp.config import ThrusterConfig
from alphadp.physics.thrusters import ThrusterSystem


class ThrustAllocator:
    """Allocate desired 3-DOF body wrench `[X, Y, N]` to `m` quadratic thrusters.

    Solves the box-constrained weighted least-squares problem:

        min_{u} || W_tau (T_thr u - tau_d) ||_2^2 + reg * || u / u_max ||_2^2
        s.t.    -u_max <= u <= u_max

    and maps individual thrust forces `u_i` to normalized RPM commands:

        a_i = sign(u_i) * sqrt(|u_i| / k_i) / n_max_i  in [-1, 1]
    """

    def __init__(
        self,
        thrusters: ThrusterConfig | ThrusterSystem | None = None,
        reg: float = 1e-4,
    ):
        if isinstance(thrusters, ThrusterSystem):
            self.system = thrusters
        else:
            self.system = ThrusterSystem(thrusters if thrusters is not None else ThrusterConfig())

        self.m: int = self.system.m
        self.T_thr: np.ndarray = self.system.T_thr.copy()
        self.k_diag: np.ndarray = self.system.k_diag.copy()
        self.n_max: np.ndarray = self.system.n_max.copy()
        self.u_max: np.ndarray = np.maximum(self.k_diag * (self.n_max ** 2), 1e-6)
        self.reg: float = float(reg)

        # Characteristic wrench scale per DOF [X, Y, N] for well-conditioned allocation
        self.tau_scale: np.ndarray = np.maximum(
            np.sum(np.abs(self.T_thr) * self.u_max[None, :], axis=1), 1.0
        )
        w_row = 1.0 / self.tau_scale
        self._A_ls = np.vstack(
            [
                w_row[:, None] * self.T_thr,
                np.sqrt(max(self.reg, 1e-12)) * np.diag(1.0 / self.u_max),
            ]
        )
        self._w_row = w_row
        self._zeros_reg = np.zeros(self.m, dtype=np.float64)

    def allocate(self, tau_d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(action_norm, thrust_forces)` for desired body wrench `tau_d (3,)`."""
        tau_arr = np.asarray(tau_d, dtype=np.float64).reshape(3)
        b = np.concatenate([self._w_row * tau_arr, self._zeros_reg])
        res = lsq_linear(self._A_ls, b, bounds=(-self.u_max, self.u_max))
        u = np.clip(res.x, -self.u_max, self.u_max)
        # Inverse quadratic RPM mapping f = k * |n| * n
        n_cmd = np.sign(u) * np.sqrt(np.abs(u) / np.maximum(self.k_diag, 1e-12))
        action = np.clip(n_cmd / np.maximum(self.n_max, 1e-12), -1.0, 1.0)
        return action, u
