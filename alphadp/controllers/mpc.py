"""Offset-free Linear-Quadratic Model Predictive Controller (MPC) for marine DP."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from alphadp.controllers.allocation import ThrustAllocator
from alphadp.controllers.base import BaseDPController
from alphadp.physics.math_utils import ssa
from alphadp.physics.mss_vessels import MSSOSVVessel


class MPCDPController(BaseDPController):
    """Box-constrained condensed MPC using normalized body wrenches `v = tau / tau_scale`.

    At each control step, predicts `horizon` steps ahead with `control_horizon` move-blocked
    wrench variables `v_0, ..., v_{Nc-1} in [-limit, limit]^3`, incorporating the EKF
    body-frame environmental bias estimate plus a bounded integral offset term for
    zero steady-state error under wind/wave/current disturbances.
    """

    def __init__(
        self,
        dt: float = 0.5,
        horizon: int = 30,
        control_horizon: int = 6,
        q_pos: float = 10.0,
        q_yaw: float = 1000.0,
        q_vel: float = 35.0,
        q_yaw_rate: float = 900.0,
        r_thrust: float = 4.0,
        r_du: float = 15.0,
        terminal_weight: float = 8.0,
        wrench_limit_frac: float = 0.85,
        use_ekf_bias_ff: bool = False,
        bias_filter_tau: float = 8.0,
        ki_offset: float = 0.20,
        name: str = "MPC",
    ):
        self.algo_name = str(name)
        vessel = MSSOSVVessel()
        self.M = vessel.M.copy()
        self.D = vessel.D.copy()
        self.M_inv = vessel.M_inv.copy()
        self.M_inv_D = vessel.M_inv_D.copy()
        self.allocator = ThrustAllocator()
        self.dt = float(dt)
        self.horizon = int(horizon)
        self.control_horizon = min(int(control_horizon), self.horizon)
        self.use_ekf_bias_ff = bool(use_ekf_bias_ff)
        self.bias_filter_tau = float(bias_filter_tau)
        self.ki_offset = float(ki_offset)
        self.wrench_limit_frac = float(wrench_limit_frac)

        self.tau_scale = self.allocator.tau_scale
        self._qp_weights = {
            "q_pos": q_pos,
            "q_yaw": q_yaw,
            "q_vel": q_vel,
            "q_yaw_rate": q_yaw_rate,
            "r_thrust": r_thrust,
            "r_du": r_du,
            "terminal_weight": terminal_weight,
        }
        self._build_qp_matrices(**self._qp_weights)

        # Warm-start, offset-free, and solver telemetry state
        self._v_prev = np.zeros(3, dtype=np.float64)
        self._v_warm = np.zeros(3 * self.control_horizon, dtype=np.float64)
        self._b_int_ned = np.zeros(3, dtype=np.float64)
        self._b_filt = np.zeros(3, dtype=np.float64)
        self.solve_count = 0
        self.solve_fail_count = 0
        self.last_solve_success = True
        self.last_solve_status = 0
        self.last_solve_nit = 0
        self.last_solve_message = ""

    def _build_qp_matrices(
        self,
        q_pos: float,
        q_yaw: float,
        q_vel: float,
        q_yaw_rate: float,
        r_thrust: float,
        r_du: float,
        terminal_weight: float,
    ) -> None:
        dt = self.dt
        nx, nu, np_h, nc = 6, 3, self.horizon, self.control_horizon

        # Discrete semi-implicit Euler dynamics for x = [e_x, e_y, e_psi, u, v, r]
        # where e = R(psi_0)^T (eta_ref - eta)
        I3 = np.eye(3, dtype=np.float64)
        Z3 = np.zeros((3, 3), dtype=np.float64)
        A_v = I3 - dt * self.M_inv_D
        B_v = dt * self.M_inv * self.tau_scale[None, :]
        G_v = dt * self.M_inv

        A_d = np.block([[I3, -dt * A_v], [Z3, A_v]])
        B_d = np.vstack([-dt * B_v, B_v])
        G_d = np.vstack([-dt * G_v, G_v])

        # Condensed prediction: X = Phi @ x0 + Gamma @ V + Gamma_b @ b
        Phi = np.zeros((np_h * nx, nx), dtype=np.float64)
        Gamma = np.zeros((np_h * nx, nc * nu), dtype=np.float64)
        Gamma_b = np.zeros((np_h * nx, 3), dtype=np.float64)

        A_pow = np.eye(nx, dtype=np.float64)
        B_accum = np.zeros((nx, 3), dtype=np.float64)
        for k in range(np_h):
            A_pow = A_d @ A_pow
            Phi[k * nx : (k + 1) * nx, :] = A_pow
            B_accum = A_d @ B_accum + G_d
            Gamma_b[k * nx : (k + 1) * nx, :] = B_accum

            for j in range(k + 1):
                c_idx = min(j, nc - 1)
                A_kj = np.linalg.matrix_power(A_d, k - j)
                Gamma[k * nx : (k + 1) * nx, c_idx * nu : (c_idx + 1) * nu] += A_kj @ B_d

        # Diagonal state weights (angles scaled in rad -> comparable magnitude to meters)
        q_stage = np.array([q_pos, q_pos, q_yaw, q_vel, q_vel, q_yaw_rate], dtype=np.float64)
        q_bar = np.tile(q_stage, np_h)
        q_bar[-nx:] *= float(terminal_weight)

        # Control magnitude & rate difference operator D_u @ V - c_prev
        r_bar = np.full(nc * nu, float(r_thrust), dtype=np.float64)
        D_u = np.zeros((nc * nu, nc * nu), dtype=np.float64)
        for c_idx in range(nc):
            sl = slice(c_idx * nu, (c_idx + 1) * nu)
            D_u[sl, sl] = I3
            if c_idx > 0:
                D_u[sl, slice((c_idx - 1) * nu, c_idx * nu)] = -I3

        Q_Gamma = q_bar[:, None] * Gamma
        H = 2.0 * (
            Gamma.T @ Q_Gamma
            + np.diag(r_bar)
            + float(r_du) * (D_u.T @ D_u)
        )
        # Symmetrize & add tiny ridge for guaranteed positive definiteness
        self._H = 0.5 * (H + H.T) + 1e-8 * np.eye(nc * nu, dtype=np.float64)
        # Diagonal preconditioning improves L-BFGS-B convergence by >10x on condition number
        self._h_scale = np.sqrt(np.maximum(np.diag(self._H), 1e-12))
        self._H_scaled = self._H / np.outer(self._h_scale, self._h_scale)
        self._bounds = [(-self.wrench_limit_frac, self.wrench_limit_frac)] * (nc * nu)
        self._bounds_scaled = [
            (-self.wrench_limit_frac * float(sc), self.wrench_limit_frac * float(sc))
            for sc in self._h_scale
        ]
        self._two_G_Q = 2.0 * Q_Gamma.T
        self._Phi = Phi
        self._Gamma_b = Gamma_b
        self._two_r_du_Du_T = 2.0 * float(r_du) * D_u.T

    def reset(self) -> None:
        self._v_prev = np.zeros(3, dtype=np.float64)
        self._v_warm = np.zeros(3 * self.control_horizon, dtype=np.float64)
        self._b_int_ned = np.zeros(3, dtype=np.float64)
        self._b_filt = np.zeros(3, dtype=np.float64)
        self.solve_count = 0
        self.solve_fail_count = 0
        self.last_solve_success = True
        self.last_solve_status = 0
        self.last_solve_nit = 0
        self.last_solve_message = ""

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
        """Compute MPC action; `nu_ref`/`nu_ref_dot` are in the vessel's current body frame."""
        dt_f = float(dt)
        if dt_f <= 0.0:
            raise ValueError(f"MPC control period dt must be > 0, got {dt_f}.")
        if abs(dt_f - self.dt) > 1e-9:
            self.dt = dt_f
            self._build_qp_matrices(**self._qp_weights)

        eta_e = np.asarray(eta_est, dtype=np.float64).reshape(3)
        nu_e = np.asarray(nu_est, dtype=np.float64).reshape(3)
        eta_r = np.asarray(eta_ref, dtype=np.float64).reshape(3)
        nu_r = np.zeros(3, dtype=np.float64) if nu_ref is None else np.asarray(nu_ref, dtype=np.float64).reshape(3)
        nu_rd = (
            np.zeros(3, dtype=np.float64)
            if nu_ref_dot is None
            else np.asarray(nu_ref_dot, dtype=np.float64).reshape(3)
        )

        e_n = eta_r[0] - eta_e[0]
        e_e = eta_r[1] - eta_e[1]
        e_psi = ssa(eta_r[2] - eta_e[2])

        c = np.cos(eta_e[2])
        s = np.sin(eta_e[2])
        e_b = np.array([c * e_n + s * e_e, -s * e_n + c * e_e, e_psi], dtype=np.float64)
        e_nu = nu_e - nu_r
        x0 = np.concatenate([e_b, e_nu])

        # Offset-free disturbance estimate: low-pass filtered EKF body bias + bounded integrator
        if self.ki_offset > 0.0:
            e_ned = np.array([e_n, e_e, e_psi], dtype=np.float64)
            # Only integrate close to setpoint to avoid windup during large slews
            if np.hypot(e_n, e_e) < 3.0 and abs(e_psi) < np.deg2rad(15.0):
                self._b_int_ned -= dt_f * self.ki_offset * (self.tau_scale * np.array([0.1, 0.1, 0.15])) * e_ned
                b_lim = 0.30 * self.tau_scale
                self._b_int_ned = np.clip(self._b_int_ned, -b_lim, b_lim)

        b_int_body = np.array(
            [
                c * self._b_int_ned[0] + s * self._b_int_ned[1],
                -s * self._b_int_ned[0] + c * self._b_int_ned[1],
                self._b_int_ned[2],
            ],
            dtype=np.float64,
        )
        b_eff = b_int_body.copy()
        if self.use_ekf_bias_ff and bias_body_est is not None:
            b_raw = np.asarray(bias_body_est, dtype=np.float64).reshape(3)
            b_raw = np.clip(b_raw, -0.35 * self.tau_scale, 0.35 * self.tau_scale)
            # Smooth noisy EKF yaw-moment spikes before injecting into multi-step prediction
            if self.bias_filter_tau > 0.0:
                alpha = float(np.clip(dt_f / (self.bias_filter_tau + dt_f), 0.0, 1.0))
                self._b_filt = (1.0 - alpha) * self._b_filt + alpha * b_raw
            else:
                self._b_filt = b_raw
            # Keep surge/sway bias feedforward; suppress unphysical yaw-bias noise spikes
            b_ff = self._b_filt.copy()
            b_ff[2] = np.clip(b_ff[2], -0.05 * self.tau_scale[2], 0.05 * self.tau_scale[2])
            b_eff = b_eff + b_ff

        # Equivalent disturbance shift from smooth reference trajectory dynamics
        tau_ff = self.M @ nu_rd + self.D @ nu_r
        b_eff = b_eff - tau_ff

        c_prev = np.zeros(3 * self.control_horizon, dtype=np.float64)
        c_prev[:3] = self._v_prev

        x_free = self._Phi @ x0 + self._Gamma_b @ b_eff
        g = self._two_G_Q @ x_free - self._two_r_du_Du_T @ c_prev

        h_scale = self._h_scale
        H_s = self._H_scaled
        g_s = g / h_scale
        z0 = self._v_warm * h_scale

        def _obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            Hz = H_s @ z
            return float(0.5 * np.dot(z, Hz) + np.dot(g_s, z)), Hz + g_s

        res = minimize(
            _obj_and_grad,
            z0,
            method="L-BFGS-B",
            jac=True,
            bounds=self._bounds_scaled,
            options={"maxiter": 100, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.solve_count += 1
        self.last_solve_success = bool(res.success)
        self.last_solve_status = int(res.status)
        self.last_solve_nit = int(res.nit)
        self.last_solve_message = str(res.message)
        if not res.success:
            self.solve_fail_count += 1

        if np.all(np.isfinite(res.x)):
            v_opt = np.clip(res.x / h_scale, -self.wrench_limit_frac, self.wrench_limit_frac)
        else:
            v_opt = np.clip(self._v_warm, -self.wrench_limit_frac, self.wrench_limit_frac)
        v0 = v_opt[:3]
        self._v_prev = v0.copy()
        # Shift warm-start
        if self.control_horizon > 1:
            self._v_warm[:-3] = v_opt[3:]
            self._v_warm[-3:] = v_opt[-3:]
        else:
            self._v_warm[:] = v0

        tau_0 = v0 * self.tau_scale
        action, _ = self.allocator.allocate(tau_0)
        return action
