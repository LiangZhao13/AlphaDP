"""15-state Marine DP Extended Kalman Filter (wave filtering + bias estimation)."""

from __future__ import annotations

import numpy as np

from alphadp.config import EKFConfig
from alphadp.physics.math_utils import ssa
from alphadp.physics.mss_vessels import MSSOSVVessel


class MarineDPEKF:
    """Batched 15-state Marine DP Extended Kalman Filter.

    State vector x (length 15):
        x[0:3]   = xi_w     (wave filter auxiliary state)
        x[3:6]   = eta_w    (1st-order wave-frequency motion estimate in NED)
        x[6:9]   = eta      (low-frequency vessel pose [N, E, psi] estimate in NED)
        x[9:12]  = nu       (low-frequency vessel velocity [u, v, r] estimate in body frame)
        x[12:15] = b_scaled (scaled NED environmental bias; b = bias_scale * b_scaled)

    Uses analytical Jacobian linearization, wrapped yaw innovation, and Joseph-form
    covariance update for guaranteed symmetry and numerical stability.
    """

    def __init__(
        self,
        vessel: MSSOSVVessel,
        config: EKFConfig | None = None,
        wave_tp_default: float = 7.5,
        num_envs: int = 1,
    ):
        if not isinstance(vessel, MSSOSVVessel):
            raise TypeError(f"Expected MSSOSVVessel, got {type(vessel).__name__}.")
        self.vessel = vessel
        self.config = config if config is not None else EKFConfig()
        self.num_envs = int(num_envs)

        self.M_inv = vessel.M_inv
        self.M_inv_D = vessel.M_inv_D

        if self.config.wave_omega0 is not None:
            self.omega0 = float(self.config.wave_omega0)
        else:
            self.omega0 = float(2.0 * np.pi / max(wave_tp_default, 1.0))
        self.lam = float(self.config.wave_lambda)
        self.T_b = float(self.config.bias_time_constant)
        self.bias_scale = np.asarray(self.config.bias_scale, dtype=np.float64)
        self.M_inv_S = self.M_inv * self.bias_scale[None, :]  # maps b_scaled -> nu_dot

        # Measurement matrix H (3 x 15)
        self.H = np.zeros((3, 15), dtype=np.float64)
        if self.config.wave_filtering:
            self.H[:, 3:6] = np.eye(3)
        self.H[:, 6:9] = np.eye(3)

        # Measurement noise covariance R (3 x 3)
        meas_std = np.asarray(self.config.measurement_std, dtype=np.float64)
        self.R = np.diag(meas_std * meas_std)

        # Continuous-time process noise covariance Q_c (15 x 15)
        # Applied discretely as Q_d = dt * Q_c (with small floor on eta for conditioning)
        q_diag = np.zeros(15, dtype=np.float64)
        q_diag[0:3] = 1e-6
        if self.config.wave_filtering:
            q_diag[3:6] = np.asarray(self.config.q_wave, dtype=np.float64) ** 2
        else:
            q_diag[3:6] = 1e-10
        q_diag[6:9] = np.array([1e-6, 1e-6, 1e-8], dtype=np.float64)
        q_diag[9:12] = np.asarray(self.config.q_nu, dtype=np.float64) ** 2
        q_diag[12:15] = np.asarray(self.config.q_bias, dtype=np.float64) ** 2
        self.Q_c = np.diag(q_diag)

        # Initial covariance P0 (15 x 15)
        p0_diag = np.array(
            [
                0.2, 0.2, 0.002,       # xi_w
                0.5, 0.5, 0.005,       # eta_w
                0.2, 0.2, 0.01,        # eta
                0.05, 0.05, 0.002,     # nu
                1.0, 1.0, 0.25,        # b_scaled
            ],
            dtype=np.float64,
        )
        self.P0 = np.diag(p0_diag)
        self.I15 = np.eye(15, dtype=np.float64)

        # Batched state and covariance buffers
        self.x = np.zeros((self.num_envs, 15), dtype=np.float64)
        self.P = np.broadcast_to(self.P0, (self.num_envs, 15, 15)).copy()

    def reset(self, indices: np.ndarray | None = None, eta_init: np.ndarray | None = None) -> None:
        """Reset EKF state and covariance for selected (or all) environments."""
        if indices is None:
            idx = np.arange(self.num_envs)
        else:
            idx = np.asarray(indices, dtype=np.int64)
        if len(idx) == 0:
            return

        self.x[idx] = 0.0
        if eta_init is not None:
            eta_arr = np.asarray(eta_init, dtype=np.float64)
            if eta_arr.ndim == 1:
                self.x[idx, 6:9] = eta_arr[None, :]
            else:
                self.x[idx, 6:9] = eta_arr
            self.x[idx, 8] = ssa(self.x[idx, 8])
        self.P[idx] = self.P0

    def _build_jacobian_F(self, dt: float) -> np.ndarray:
        """Vectorized discretized Jacobian F = I + dt * A of shape (N, 15, 15)."""
        N = self.num_envs
        F = np.broadcast_to(self.I15, (N, 15, 15)).copy()

        w0_sq = self.omega0 * self.omega0
        two_lam_w0 = 2.0 * self.lam * self.omega0

        # Wave filter block (0:6)
        F[:, 0, 3] = dt
        F[:, 1, 4] = dt
        F[:, 2, 5] = dt
        F[:, 3, 0] = -dt * w0_sq
        F[:, 4, 1] = -dt * w0_sq
        F[:, 5, 2] = -dt * w0_sq
        F[:, 3, 3] = 1.0 - dt * two_lam_w0
        F[:, 4, 4] = 1.0 - dt * two_lam_w0
        F[:, 5, 5] = 1.0 - dt * two_lam_w0

        psi = self.x[:, 8]
        u = self.x[:, 9]
        v = self.x[:, 10]
        bx = self.x[:, 12] * self.bias_scale[0]
        by = self.x[:, 13] * self.bias_scale[1]
        c = np.cos(psi)
        s = np.sin(psi)

        # eta_dot = R(psi) * nu
        # d(eta_dot)/d(nu) = R(psi)
        F[:, 6, 9] = dt * c
        F[:, 6, 10] = -dt * s
        F[:, 7, 9] = dt * s
        F[:, 7, 10] = dt * c
        F[:, 8, 11] = dt

        # d(eta_dot)/d(psi) = [-s*u - c*v, c*u - s*v, 0]
        F[:, 6, 8] = dt * (-s * u - c * v)
        F[:, 7, 8] = dt * (c * u - s * v)

        # d(nu_dot)/d(nu) = -M_inv * D
        F[:, 9:12, 9:12] = self.I15[:3, :3] - dt * self.M_inv_D

        # d(nu_dot)/d(b_scaled) = M_inv * R(psi)^T * diag(bias_scale)
        # R(psi)^T has top-left [[c, s], [-s, c]]
        s0, s1, s2 = self.bias_scale[0], self.bias_scale[1], self.bias_scale[2]
        m_inv = self.M_inv
        for row in range(3):
            F[:, 9 + row, 12] = dt * s0 * (m_inv[row, 0] * c - m_inv[row, 1] * s)
            F[:, 9 + row, 13] = dt * s1 * (m_inv[row, 0] * s + m_inv[row, 1] * c)
            F[:, 9 + row, 14] = dt * s2 * m_inv[row, 2]

        # d(nu_dot)/d(psi) = M_inv * d(R(psi)^T * b_ned)/d(psi)
        dRtb_0 = -s * bx + c * by
        dRtb_1 = -c * bx - s * by
        for row in range(3):
            F[:, 9 + row, 8] = dt * (m_inv[row, 0] * dRtb_0 + m_inv[row, 1] * dRtb_1)

        # Bias Gauss-Markov decay
        decay = 1.0 - dt / self.T_b
        F[:, 12, 12] = decay
        F[:, 13, 13] = decay
        F[:, 14, 14] = decay

        return F

    def predict(self, tau_thruster: np.ndarray, dt: float) -> None:
        """EKF time-update (prediction) step at physics timestep dt."""
        F = self._build_jacobian_F(dt)

        xi_w = self.x[:, 0:3]
        eta_w = self.x[:, 3:6]
        eta = self.x[:, 6:9]
        nu = self.x[:, 9:12]
        b_s = self.x[:, 12:15]
        b_ned = b_s * self.bias_scale[None, :]

        # Rotate NED bias into body frame: R(psi)^T * b_ned
        psi = eta[:, 2]
        c = np.cos(psi)
        s = np.sin(psi)
        b_body = np.column_stack(
            [
                c * b_ned[:, 0] + s * b_ned[:, 1],
                -s * b_ned[:, 0] + c * b_ned[:, 1],
                b_ned[:, 2],
            ]
        )

        # Semi-implicit Euler matching vessel physics
        nu_dot = (tau_thruster + b_body) @ self.M_inv.T - nu @ self.M_inv_D.T
        nu_next = nu + dt * nu_dot
        eta_next = np.empty_like(eta)
        eta_next[:, 0] = eta[:, 0] + dt * (c * nu[:, 0] - s * nu[:, 1])
        eta_next[:, 1] = eta[:, 1] + dt * (s * nu[:, 0] + c * nu[:, 1])
        eta_next[:, 2] = ssa(psi + dt * nu[:, 2])

        if self.config.wave_filtering:
            w0_sq = self.omega0 * self.omega0
            two_lam_w0 = 2.0 * self.lam * self.omega0
            xi_next = xi_w + dt * eta_w
            eta_w_next = eta_w + dt * (-w0_sq * xi_w - two_lam_w0 * eta_w)
        else:
            xi_next = np.zeros_like(xi_w)
            eta_w_next = np.zeros_like(eta_w)

        b_s_next = b_s * (1.0 - dt / self.T_b)

        self.x[:, 0:3] = xi_next
        self.x[:, 3:6] = eta_w_next
        self.x[:, 6:9] = eta_next
        self.x[:, 9:12] = nu_next
        self.x[:, 12:15] = b_s_next

        # Covariance prediction: P = F P F^T + dt * Q_c
        self.P = F @ self.P @ np.swapaxes(F, -1, -2) + dt * self.Q_c

    def update(self, eta_meas: np.ndarray) -> None:
        """EKF measurement-update (correction) step using GNSS + gyro pose."""
        y = np.asarray(eta_meas, dtype=np.float64)
        y_hat = self.x[:, 6:9] + (self.x[:, 3:6] if self.config.wave_filtering else 0.0)
        innov = y - y_hat
        innov[:, 2] = ssa(innov[:, 2])

        H = self.H
        PHt = np.einsum("nij,kj->nik", self.P, H)  # (N, 15, 3)
        S = np.einsum("ij,njk->nik", H, PHt) + self.R  # (N, 3, 3)

        # Solve S^T K^T = PHt^T -> K (N, 15, 3)
        K_T = np.linalg.solve(np.swapaxes(S, -1, -2), np.swapaxes(PHt, -1, -2))
        K = np.swapaxes(K_T, -1, -2)

        # State update
        self.x = self.x + np.einsum("nik,nk->ni", K, innov)
        self.x[:, 8] = ssa(self.x[:, 8])

        # Joseph-form covariance update for numerical stability
        I_KH = self.I15[None, :, :] - np.einsum("nik,kj->nij", K, H)
        KRKt = np.einsum("nik,kl,njl->nij", K, self.R, K)
        P_new = I_KH @ self.P @ np.swapaxes(I_KH, -1, -2) + KRKt
        self.P = 0.5 * (P_new + np.swapaxes(P_new, -1, -2))

    def step(self, tau_thruster: np.ndarray, eta_meas: np.ndarray, dt: float) -> None:
        """Run one predict + update EKF cycle."""
        self.predict(tau_thruster, dt)
        self.update(eta_meas)

    @property
    def eta_hat(self) -> np.ndarray:
        """Estimated low-frequency pose [N, E, psi] in NED, shape (N, 3)."""
        return self.x[:, 6:9].copy()

    @property
    def nu_hat(self) -> np.ndarray:
        """Estimated low-frequency velocity [u, v, r] in body frame, shape (N, 3)."""
        return self.x[:, 9:12].copy()

    @property
    def eta_wf_hat(self) -> np.ndarray:
        """Estimated 1st-order wave-frequency motion in NED, shape (N, 3)."""
        return self.x[:, 3:6].copy()

    @property
    def bias_ned_hat(self) -> np.ndarray:
        """Estimated unmodeled environmental bias force/moment in NED, shape (N, 3)."""
        return self.x[:, 12:15] * self.bias_scale[None, :]

    @property
    def bias_body_hat(self) -> np.ndarray:
        """Estimated unmodeled environmental bias rotated into vessel body frame, shape (N, 3)."""
        b_ned = self.bias_ned_hat
        psi = self.x[:, 8]
        c = np.cos(psi)
        s = np.sin(psi)
        return np.column_stack(
            [
                c * b_ned[:, 0] + s * b_ned[:, 1],
                -s * b_ned[:, 0] + c * b_ned[:, 1],
                b_ned[:, 2],
            ]
        )
