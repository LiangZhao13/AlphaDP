"""3-DOF vessel dynamics interface (`BaseVessel`) and default Supply Vessel model."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from alphadp.config import VesselConfig


class BaseVessel(ABC):
    """Abstract base class for user-defined 3-DOF marine vessels (Level 3 API).

    Subclasses only need to implement `acceleration(eta, nu, tau, current)`,
    returning body-frame acceleration `[u_dot, v_dot, r_dot]` for 1D `(3,)` inputs:
        - `eta`: NED pose `[N, E, psi]` (m, m, rad)
        - `nu`: body velocity `[u, v, r]` (m/s, m/s, rad/s)
        - `tau`: total generalized body force/moment `[X, Y, N]` (N, N, N*m)
        - `current`: body-frame current velocity `[u_c, v_c, r_c]` (m/s, m/s, rad/s)

    Linearized matrices (`M`, `D`, `M_inv`, `M_inv_D`) used by the EKF observer and
    classical PID/MPC controllers are auto-estimated via central finite differences
    around equilibrium unless explicitly provided via `_M` and `_D`.
    """

    config: VesselConfig
    _M: np.ndarray | None = None
    _D: np.ndarray | None = None
    _M_inv: np.ndarray | None = None
    _M_inv_D: np.ndarray | None = None

    @abstractmethod
    def acceleration(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Compute body-frame acceleration `nu_dot` of shape `(3,)`."""

    def acceleration_batch(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Compute batched body-frame acceleration `nu_dot` of shape `(N, 3)`.

        Subclasses may override this for vectorized NumPy throughput.
        """
        eta_a = np.asarray(eta, dtype=np.float64)
        nu_a = np.asarray(nu, dtype=np.float64)
        tau_a = np.asarray(tau, dtype=np.float64)
        cur_a = np.asarray(current, dtype=np.float64)
        n = eta_a.shape[0]
        out = np.empty((n, 3), dtype=np.float64)
        for i in range(n):
            out[i] = np.asarray(
                self.acceleration(eta_a[i], nu_a[i], tau_a[i], cur_a[i]),
                dtype=np.float64,
            ).reshape(3)
        return out

    def _get_vessel_config(self) -> VesselConfig:
        cfg = getattr(self, "config", None)
        return cfg if isinstance(cfg, VesselConfig) else VesselConfig()

    def _linearize_if_needed(self) -> None:
        if self._M is not None and self._D is not None and self._M_inv is not None and self._M_inv_D is not None:
            return

        zero = np.zeros(3, dtype=np.float64)
        # Estimate M_inv = d(nu_dot) / d(tau) at equilibrium
        # Try ship-scale perturbations first, fall back to smaller scale for USVs/models.
        cfg = self._get_vessel_config()
        m_scale = max(float(getattr(cfg, "mass", 1.0)), 1.0)
        L_scale = max(float(getattr(cfg, "length", 1.0)), 1.0)
        eps_tau = np.array(
            [
                max(1.0, 1e-3 * m_scale),
                max(1.0, 1e-3 * m_scale),
                max(1.0, 1e-3 * m_scale * L_scale),
            ],
            dtype=np.float64,
        )

        m_inv = np.zeros((3, 3), dtype=np.float64)
        for j in range(3):
            dtau = np.zeros(3, dtype=np.float64)
            dtau[j] = eps_tau[j]
            a_pos = np.asarray(self.acceleration(zero, zero, dtau, zero), dtype=np.float64).reshape(3)
            a_neg = np.asarray(self.acceleration(zero, zero, -dtau, zero), dtype=np.float64).reshape(3)
            m_inv[:, j] = (a_pos - a_neg) / (2.0 * eps_tau[j])

        # Symmetrize slightly if numerical noise occurred
        if not np.all(np.isfinite(m_inv)) or abs(np.linalg.det(m_inv)) < 1e-30:
            # Fallback unit-scale perturbation
            eps_tau = np.array([1e3, 1e3, 1e5], dtype=np.float64)
            for j in range(3):
                dtau = np.zeros(3, dtype=np.float64)
                dtau[j] = eps_tau[j]
                a_pos = np.asarray(self.acceleration(zero, zero, dtau, zero), dtype=np.float64).reshape(3)
                a_neg = np.asarray(self.acceleration(zero, zero, -dtau, zero), dtype=np.float64).reshape(3)
                m_inv[:, j] = (a_pos - a_neg) / (2.0 * eps_tau[j])

        m_mat = np.linalg.inv(m_inv)

        # Estimate A_nu = d(nu_dot) / d(nu) at equilibrium -> D = -M @ A_nu
        eps_nu = np.array([1e-3, 1e-3, 1e-4], dtype=np.float64)
        a_nu = np.zeros((3, 3), dtype=np.float64)
        for j in range(3):
            dnu = np.zeros(3, dtype=np.float64)
            dnu[j] = eps_nu[j]
            a_pos = np.asarray(self.acceleration(zero, dnu, zero, zero), dtype=np.float64).reshape(3)
            a_neg = np.asarray(self.acceleration(zero, -dnu, zero, zero), dtype=np.float64).reshape(3)
            a_nu[:, j] = (a_pos - a_neg) / (2.0 * eps_nu[j])

        m_inv_d = -a_nu
        d_mat = m_mat @ m_inv_d

        self._M = m_mat
        self._D = d_mat
        self._M_inv = m_inv
        self._M_inv_D = m_inv_d

    @property
    def M(self) -> np.ndarray:
        self._linearize_if_needed()
        assert self._M is not None
        return self._M

    @M.setter
    def M(self, value: np.ndarray) -> None:
        self._M = np.asarray(value, dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        self._linearize_if_needed()
        assert self._D is not None
        return self._D

    @D.setter
    def D(self, value: np.ndarray) -> None:
        self._D = np.asarray(value, dtype=np.float64)

    @property
    def M_inv(self) -> np.ndarray:
        self._linearize_if_needed()
        assert self._M_inv is not None
        return self._M_inv

    @M_inv.setter
    def M_inv(self, value: np.ndarray) -> None:
        self._M_inv = np.asarray(value, dtype=np.float64)

    @property
    def M_inv_D(self) -> np.ndarray:
        self._linearize_if_needed()
        assert self._M_inv_D is not None
        return self._M_inv_D

    @M_inv_D.setter
    def M_inv_D(self, value: np.ndarray) -> None:
        self._M_inv_D = np.asarray(value, dtype=np.float64)

    def current_drag_force(self, nu_current: np.ndarray) -> np.ndarray:
        """Equivalent linearized body-frame current drag force `D @ nu_c` for diagnostics."""
        return np.asarray(nu_current, dtype=np.float64) @ self.D.T


class SupplyVesselModel(BaseVessel):
    """Linear 3-DOF supply vessel DP model matching the baseline formulation:

        M * nu_dot + D * (nu - nu_c) = tau
        eta_dot = R(psi) * nu
    """

    def __init__(self, config: VesselConfig | None = None):
        self.config = config if config is not None else VesselConfig()
        L = self.config.length
        g = self.config.g
        mass = self.config.mass

        T = np.diag([1.0, 1.0, 1.0 / L])
        Tinv = np.diag([1.0, 1.0, L])

        Mbis = np.asarray(self.config.m_bis, dtype=np.float64)
        Dbis = np.asarray(self.config.d_bis, dtype=np.float64)

        self._M = mass * (Tinv @ Tinv) @ (T @ Mbis @ Tinv)
        self._D = mass * (Tinv @ Tinv) @ (np.sqrt(g / L) * T @ Dbis @ Tinv)
        self._M_inv = np.linalg.inv(self._M)
        self._M_inv_D = self._M_inv @ self._D

    def dynamics(self, x: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, float]:
        """Scalar state derivative xdot = [eta_dot, nu_dot] matching original supply_dynamics."""
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        tau_arr = np.asarray(tau, dtype=np.float64).reshape(-1, 1)
        if x_arr.shape[0] != 6:
            raise ValueError("x must be size 6")
        if tau_arr.shape[0] != 3:
            raise ValueError("tau must be size 3")

        psi = x_arr[2, 0]
        c = np.cos(psi)
        s = np.sin(psi)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        A_top = np.hstack((np.zeros((3, 3)), R))
        A_bot = np.hstack((np.zeros((3, 3)), -self._M_inv_D))
        A = np.vstack((A_top, A_bot))
        B = np.vstack((np.zeros((3, 3)), self._M_inv))

        xdot = (A @ x_arr + B @ tau_arr).flatten()
        U = float(np.sqrt(x_arr[3, 0] ** 2 + x_arr[4, 0] ** 2))
        return xdot, U

    def accel_batched(self, nu_rel: np.ndarray, tau_total: np.ndarray) -> np.ndarray:
        """Compute body-frame acceleration nu_dot for shape (N, 3) arrays."""
        return tau_total @ self._M_inv.T - nu_rel @ self._M_inv_D.T

    def acceleration(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Compute body-frame acceleration for 1D `(3,)` vectors."""
        nu_rel = np.asarray(nu, dtype=np.float64) - np.asarray(current, dtype=np.float64)
        tau_a = np.asarray(tau, dtype=np.float64)
        return self._M_inv @ tau_a - self._M_inv_D @ nu_rel

    def acceleration_batch(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Vectorized body-frame acceleration matching baseline `accel_batched` exactly."""
        nu_rel = np.asarray(nu, dtype=np.float64) - np.asarray(current, dtype=np.float64)
        return self.accel_batched(nu_rel, np.asarray(tau, dtype=np.float64))
