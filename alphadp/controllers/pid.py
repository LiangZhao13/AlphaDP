"""Classical nonlinear MIMO PID controller for marine Dynamic Positioning (Fossen Algorithm 15.2)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from alphadp.config import ThrusterConfig, VesselConfig
from alphadp.controllers.allocation import ThrustAllocator
from alphadp.controllers.base import BaseDPController
from alphadp.physics.math_utils import ssa
from alphadp.physics.mss_vessels import MSSOSVVessel
from alphadp.physics.thrusters import ThrusterSystem
from alphadp.physics.vessel import BaseVessel


def _resolve_vessel_matrices(vessel: BaseVessel | VesselConfig | None) -> tuple[np.ndarray, np.ndarray]:
    if vessel is None:
        model: BaseVessel = MSSOSVVessel()
    elif isinstance(vessel, VesselConfig):
        model = MSSOSVVessel(vessel)
    else:
        model = vessel
    return np.asarray(model.M, dtype=np.float64), np.asarray(model.D, dtype=np.float64)


class PIDDPController(BaseDPController):
    """MIMO PID DP controller with EKF bias feedforward, anti-windup, and thrust allocation.

    Gains follow Fossen (2027) pole-placement formulas from the vessel inertia `M`:
        Kp = diag(M_ii * wn_i^2)
        Kd = diag(max(2 * zeta_i * wn_i * M_ii - D_ii, 0.25 * 2 * zeta_i * wn_i * M_ii))
        Ki = diag(ki_scale * Kp_ii * wn_i)

    Control law (body frame):
        tau_d = R(psi)^T * (Kp * e_ned + Ki * z_int) - Kd * nu_est - b_body_est
    """

    def __init__(
        self,
        vessel: BaseVessel | VesselConfig | None = None,
        thrusters: ThrusterConfig | ThrusterSystem | None = None,
        wn: Sequence[float] = (0.26, 0.26, 0.26),
        zeta: Sequence[float] = (0.95, 0.95, 1.00),
        ki_scale: float = 0.25,
        kp: Sequence[float] | None = None,
        ki: Sequence[float] | None = None,
        kd: Sequence[float] | None = None,
        use_ekf_bias_ff: bool = True,
        int_limit_frac: float = 0.45,
        name: str = "PID",
    ):
        self.algo_name = str(name)
        self.M, self.D = _resolve_vessel_matrices(vessel)
        self.allocator = ThrustAllocator(thrusters)
        self.use_ekf_bias_ff = bool(use_ekf_bias_ff)
        self.int_limit_frac = float(int_limit_frac)

        m_diag = np.maximum(np.diag(self.M), 1e-6)
        d_diag = np.maximum(np.diag(self.D), 0.0)
        wn_arr = np.asarray(wn, dtype=np.float64).reshape(3)
        zeta_arr = np.asarray(zeta, dtype=np.float64).reshape(3)

        kp_diag = m_diag * (wn_arr ** 2) if kp is None else np.asarray(kp, dtype=np.float64).reshape(3)
        kd_raw = 2.0 * zeta_arr * wn_arr * m_diag - d_diag
        kd_diag = (
            np.maximum(kd_raw, 0.25 * 2.0 * zeta_arr * wn_arr * m_diag)
            if kd is None
            else np.asarray(kd, dtype=np.float64).reshape(3)
        )
        ki_diag = (
            float(ki_scale) * kp_diag * wn_arr
            if ki is None
            else np.asarray(ki, dtype=np.float64).reshape(3)
        )

        self.kp = kp_diag
        self.kd = kd_diag
        self.ki = ki_diag
        self._z_max = (self.int_limit_frac * self.allocator.tau_scale) / np.maximum(self.ki, 1e-6)
        self.z_int = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.z_int = np.zeros(3, dtype=np.float64)

    def compute_action(
        self,
        eta_est: np.ndarray,
        nu_est: np.ndarray,
        eta_ref: np.ndarray,
        n_prop: np.ndarray,
        bias_body_est: np.ndarray | None = None,
        dt: float = 0.5,
        nu_ref: np.ndarray | None = None,
        nu_ref_dot: np.ndarray | None = None,
    ) -> np.ndarray:
        eta_e = np.asarray(eta_est, dtype=np.float64).reshape(3)
        nu_e = np.asarray(nu_est, dtype=np.float64).reshape(3)
        eta_r = np.asarray(eta_ref, dtype=np.float64).reshape(3)
        nu_r = np.zeros(3, dtype=np.float64) if nu_ref is None else np.asarray(nu_ref, dtype=np.float64).reshape(3)
        nu_rd = (
            np.zeros(3, dtype=np.float64)
            if nu_ref_dot is None
            else np.asarray(nu_ref_dot, dtype=np.float64).reshape(3)
        )

        e_ned = np.array(
            [
                eta_r[0] - eta_e[0],
                eta_r[1] - eta_e[1],
                ssa(eta_r[2] - eta_e[2]),
            ],
            dtype=np.float64,
        )

        # Anti-windup integral state in NED (keeps steady compensation valid across heading changes)
        self.z_int = np.clip(self.z_int + float(dt) * e_ned, -self._z_max, self._z_max)

        f_ned = self.kp * e_ned + self.ki * self.z_int
        c = np.cos(eta_e[2])
        s = np.sin(eta_e[2])
        f_body = np.array(
            [
                c * f_ned[0] + s * f_ned[1],
                -s * f_ned[0] + c * f_ned[1],
                f_ned[2],
            ],
            dtype=np.float64,
        )

        nu_err = nu_e - nu_r
        tau_ff = self.M @ nu_rd + self.D @ nu_r
        tau_d = f_body - self.kd * nu_err + tau_ff
        if self.use_ekf_bias_ff and bias_body_est is not None:
            tau_d = tau_d - np.asarray(bias_body_est, dtype=np.float64).reshape(3)

        action, _ = self.allocator.allocate(tau_d)
        return action
