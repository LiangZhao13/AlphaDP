"""3-DOF vessel dynamics interface (`BaseVessel`) for custom marine vessels."""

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
