"""Model-free 3rd-order critically damped DP reference model (Fossen smooth filter)."""

from __future__ import annotations

import numpy as np

from alphadp.config import ReferenceModelConfig
from alphadp.physics.math_utils import ssa


class DPReferenceModel:
    """Batched 3rd-order critically damped reference model with speed/accel saturation.

    Generates smooth, dynamically feasible trajectories `(eta_d, nu_d, nu_d_dot)`
    from piecewise-constant operator setpoints `eta_sp`, parameterized purely by
    configurable engineering limits (natural frequencies, max velocities, and max
    accelerations) with zero dependence on vessel hydrodynamic matrices (`M`, `D`)
    or thruster allocation geometry.
    """

    def __init__(
        self,
        config: ReferenceModelConfig | None = None,
        num_envs: int = 1,
    ):
        self.config = config if config is not None else ReferenceModelConfig()
        self.num_envs = int(num_envs)
        cfg = self.config

        self.wn_xy = float(cfg.wn_xy)
        self.wn_psi = float(cfg.wn_psi)
        self.v_max_xy = float(cfg.v_max_xy)
        self.v_max_psi = float(cfg.v_max_psi)
        self.a_max_xy = float(cfg.a_max_xy)
        self.a_max_psi = float(cfg.a_max_psi)

        for name, val in (
            ("wn_xy", self.wn_xy),
            ("wn_psi", self.wn_psi),
            ("v_max_xy", self.v_max_xy),
            ("v_max_psi", self.v_max_psi),
            ("a_max_xy", self.a_max_xy),
            ("a_max_psi", self.a_max_psi),
        ):
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"ReferenceModelConfig.{name} must be finite and > 0, got {val}.")

        self.wn = np.array([self.wn_xy, self.wn_xy, self.wn_psi], dtype=np.float64)

        self.eta_d = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.eta_d_dot = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.eta_d_ddot = np.zeros((self.num_envs, 3), dtype=np.float64)

    def reset(
        self,
        indices: np.ndarray | None = None,
        eta_init: np.ndarray | None = None,
        vel_init: np.ndarray | None = None,
    ) -> None:
        """Reset reference filter state to initial pose (and optional velocity)."""
        if indices is None:
            idx = np.arange(self.num_envs)
        else:
            idx = np.asarray(indices, dtype=np.int64)
        if len(idx) == 0:
            return

        if eta_init is None:
            self.eta_d[idx] = 0.0
        else:
            arr = np.asarray(eta_init, dtype=np.float64)
            self.eta_d[idx] = arr[None, :] if arr.ndim == 1 else arr
            self.eta_d[idx, 2] = ssa(self.eta_d[idx, 2])

        if vel_init is None:
            self.eta_d_dot[idx] = 0.0
        else:
            varr = np.asarray(vel_init, dtype=np.float64)
            self.eta_d_dot[idx] = varr[None, :] if varr.ndim == 1 else varr

        self.eta_d_ddot[idx] = 0.0

    def _rotate_to_body(self, vec_ned: np.ndarray, psi: np.ndarray | float | None = None) -> np.ndarray:
        psi_arr = self.eta_d[:, 2] if psi is None else np.asarray(psi, dtype=np.float64)
        c = np.cos(psi_arr)
        s = np.sin(psi_arr)
        return np.column_stack(
            [
                c * vec_ned[:, 0] + s * vec_ned[:, 1],
                -s * vec_ned[:, 0] + c * vec_ned[:, 1],
                vec_ned[:, 2],
            ]
        )

    @property
    def nu_d(self) -> np.ndarray:
        """Desired velocity in reference heading frame `R(psi_d)^T @ eta_d_dot`, shape `(N, 3)`."""
        return self._rotate_to_body(self.eta_d_dot)

    @property
    def nu_d_dot(self) -> np.ndarray:
        """Desired acceleration in reference heading frame `R(psi_d)^T @ eta_d_ddot - S(r_d) @ nu_d`."""
        nu = self.nu_d
        acc = self._rotate_to_body(self.eta_d_ddot)
        acc[:, 0] += nu[:, 2] * nu[:, 1]
        acc[:, 1] -= nu[:, 2] * nu[:, 0]
        return acc

    def nu_d_in_body(self, psi: np.ndarray | float) -> np.ndarray:
        """Project desired NED velocity into the vessel's current body frame `R(psi)^T @ eta_d_dot`."""
        return self._rotate_to_body(self.eta_d_dot, psi=psi)

    def nu_d_dot_in_body(
        self,
        psi: np.ndarray | float,
        yaw_rate: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Compute time derivative of `nu_d_in_body` in the vessel's current body frame.

        Returns `R(psi)^T @ eta_d_ddot - S(r) @ (R(psi)^T @ eta_d_dot)`.
        """
        nu_b = self.nu_d_in_body(psi)
        acc_b = self._rotate_to_body(self.eta_d_ddot, psi=psi)
        r = self.eta_d_dot[:, 2] if yaw_rate is None else np.asarray(yaw_rate, dtype=np.float64)
        acc_b[:, 0] += r * nu_b[:, 1]
        acc_b[:, 1] -= r * nu_b[:, 0]
        return acc_b

    def step(self, eta_sp: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance the 3rd-order reference model by `dt` toward setpoint `eta_sp`."""
        sp = np.asarray(eta_sp, dtype=np.float64)
        if sp.ndim == 1:
            sp = np.broadcast_to(sp[None, :], (self.num_envs, 3))

        if not self.config.enabled:
            self.eta_d = sp.copy()
            self.eta_d[:, 2] = ssa(self.eta_d[:, 2])
            self.eta_d_dot.fill(0.0)
            self.eta_d_ddot.fill(0.0)
            return self.eta_d.copy(), self.nu_d, self.nu_d_dot

        dt_f = float(dt)
        wn = self.wn
        vel_prev = self.eta_d_dot

        err = sp - self.eta_d
        err[:, 2] = ssa(err[:, 2])

        # Zero-overshoot steady-speed error saturation: (s + wn)^3 => v_ss = (wn / 3) * err_sat
        err_max_xy = 3.0 * self.v_max_xy / max(self.wn_xy, 1e-6)
        err_max_psi = 3.0 * self.v_max_psi / max(self.wn_psi, 1e-6)
        err_eff = err.copy()
        d_xy = np.hypot(err_eff[:, 0], err_eff[:, 1])
        scale_e = np.where(d_xy > err_max_xy, err_max_xy / np.maximum(d_xy, 1e-12), 1.0)
        err_eff[:, 0] *= scale_e
        err_eff[:, 1] *= scale_e
        err_eff[:, 2] = np.clip(err_eff[:, 2], -err_max_psi, err_max_psi)

        jerk = (
            (wn[None, :] ** 3) * err_eff
            - (3.0 * wn[None, :] ** 2) * vel_prev
            - (3.0 * wn[None, :]) * self.eta_d_ddot
        )

        acc = self.eta_d_ddot + dt_f * jerk
        a_xy = np.hypot(acc[:, 0], acc[:, 1])
        scale_a = np.where(a_xy > self.a_max_xy, self.a_max_xy / np.maximum(a_xy, 1e-12), 1.0)
        acc[:, 0] *= scale_a
        acc[:, 1] *= scale_a
        acc[:, 2] = np.clip(acc[:, 2], -self.a_max_psi, self.a_max_psi)

        vel = vel_prev + dt_f * acc
        v_xy = np.hypot(vel[:, 0], vel[:, 1])
        scale_v = np.where(v_xy > self.v_max_xy, self.v_max_xy / np.maximum(v_xy, 1e-12), 1.0)
        vel[:, 0] *= scale_v
        vel[:, 1] *= scale_v
        vel[:, 2] = np.clip(vel[:, 2], -self.v_max_psi, self.v_max_psi)

        # Keep stored NED acceleration consistent with discrete velocity after saturation
        acc_eff = (vel - vel_prev) / max(dt_f, 1e-12)

        eta = self.eta_d + dt_f * vel
        eta[:, 2] = ssa(eta[:, 2])

        self.eta_d = eta
        self.eta_d_dot = vel
        self.eta_d_ddot = acc_eff
        return self.eta_d.copy(), self.nu_d, self.nu_d_dot
