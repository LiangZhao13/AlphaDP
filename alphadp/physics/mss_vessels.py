"""Authentic 82.8 m nonlinear Offshore Supply Vessel model from Thor I. Fossen's MSS Toolbox.

References:
  - MSS `CRAFT/SHIP/models/osv.m` & `CRAFT/SHIP/SIMosv.m`
  - MSS `HYDRO/vessels_capytaine/supply/supply.mat` (Capytaine BEM zero-frequency added mass)
  - MSS `LIBRARY/modeling/XuuITTC.m` (ITTC-1957 quadratic surge drag)
  - MSS `LIBRARY/modeling/crossFlowDrag.m` (20-strip Hoerner cross-flow drag)
  - Fossen, T. I. (2027). *Handbook of Marine Craft Hydrodynamics and Motion Control*, 3rd ed.
"""

from __future__ import annotations

import numpy as np

from alphadp.config import MSS_OSV_VESSEL_SPEC, _VesselSpec


class MSSOSVVessel:
    """Fixed nonlinear 3-DOF 82.8 m Offshore Supply Vessel (MSS Toolbox `osv.m` / `supply.mat`).

    Dynamics in the body-fixed coordinate origin (CO, midships on design waterline):

        M * nu_dot + C_RB(nu) * nu + C_A(nu_r) * nu_r + D_nl(u_r) * nu_r = tau + tau_crossflow

    Includes:
      - Rigid-body + Capytaine zero-frequency added mass shifted from CG (`x_g = -5.386 m`) to CO.
      - Nonlinear rigid-body and added-mass Coriolis-centripetal coupling.
      - ITTC-1957 quadratic surge drag (`XuuITTC`) blended with low-frequency linear damping.
      - 20-strip Hoerner cross-flow drag (`crossFlowDrag`, `Cd_2D = 0.80` for `B/T = 3.2`).
    """

    def __init__(self) -> None:
        cfg = MSS_OSV_VESSEL_SPEC
        self._config: _VesselSpec = cfg
        self.lpp = float(cfg.length)
        self.beam = float(cfg.beam)
        self.draft = float(cfg.draft)
        self.mass = float(cfg.mass)
        self.rho = float(cfg.rho)
        self.c_b = float(cfg.c_b)
        self.x_g = float(cfg.x_g)
        self.cd_2d = float(cfg.cd_2d)
        self.n_strips = int(cfg.n_strips)

        # Rigid-body inertia at CG (3-DOF: surge, sway, yaw) from supply.mat MRB[0,1,5]
        mrb_cg = np.array(
            [
                [6.3622085e6, 0.0, 0.0],
                [0.0, 6.3622085e6, 0.0],
                [0.0, 0.0, 2.72614272e9],
            ],
            dtype=np.float64,
        )
        # Zero-frequency added mass at CG from supply.mat A(w=0)[0,1,5], port-starboard symmetric
        ma_cg = np.array(
            [
                [4.39143922e5, 0.0, 0.0],
                [0.0, 4.42190867e6, 8.04994655e6],
                [0.0, 8.04994655e6, 1.36113066e9],
            ],
            dtype=np.float64,
        )

        # Shift from CG to CO at midships on design waterline: nu_CG = H * nu_CO
        H = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, self.x_g],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.MRB = H.T @ mrb_cg @ H
        self.MA = H.T @ ma_cg @ H
        self._M = self.MRB + self.MA
        self._M_inv = np.linalg.inv(self._M)

        # Low-frequency DP linear viscous damping at CO (positive-definite, symmetric coupling)
        t1, t2, t6 = (float(cfg.t_126[0]), float(cfg.t_126[1]), float(cfg.t_126[2]))
        d_diag = np.array(
            [
                self._M[0, 0] / max(t1, 1.0),
                self._M[1, 1] / max(t2, 1.0),
                self._M[2, 2] / max(t6, 1.0),
            ],
            dtype=np.float64,
        )
        d_mat = np.diag(d_diag)
        # Retain slight physical sway-yaw coupling from CG offset
        d_mat[1, 2] = -0.20 * self.x_g * d_diag[1]
        d_mat[2, 1] = d_mat[1, 2]
        self._D = d_mat
        self._M_inv_D = self._M_inv @ self._D

        # Mark fixed vessel matrices read-only
        for arr in (self.MRB, self.MA, self._M, self._M_inv, self._D, self._M_inv_D):
            arr.setflags(write=False)

        # Precompute strip midpoints & wetted surface area for vectorized cross-flow & ITTC drag
        dx = self.lpp / self.n_strips
        self._strip_dx = dx
        self._strip_x = -0.5 * self.lpp + (np.arange(self.n_strips, dtype=np.float64) + 0.5) * dx
        self._cf_coeff = 0.5 * self.rho * self.draft * self.cd_2d * dx
        self._wetted_area = 1.025 * self.lpp * (self.c_b * self.beam + 1.7 * self.draft)

        # Cache symmetric matrix entries for fast Coriolis evaluation
        self._rb11 = float(self.MRB[0, 0])
        self._rb22 = float(self.MRB[1, 1])
        self._rb23 = float(self.MRB[1, 2])
        self._ma11 = float(self.MA[0, 0])
        self._ma22 = float(self.MA[1, 1])
        self._ma23 = float(self.MA[1, 2])

    @property
    def config(self) -> _VesselSpec:
        return self._config

    @property
    def M(self) -> np.ndarray:
        return self._M

    @property
    def D(self) -> np.ndarray:
        return self._D

    @property
    def M_inv(self) -> np.ndarray:
        return self._M_inv

    @property
    def M_inv_D(self) -> np.ndarray:
        return self._M_inv_D

    def current_drag_force(self, nu_current: np.ndarray) -> np.ndarray:
        """Linearized body-frame current drag approximation `D @ nu_c`."""
        return np.asarray(nu_current, dtype=np.float64) @ self._D.T

    def equivalent_current_load(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Exact nonlinear equivalent body-frame current load `M @ (f(..., nu_c) - f(..., 0))`."""
        eta_a = np.asarray(eta, dtype=np.float64)
        nu_a = np.asarray(nu, dtype=np.float64)
        tau_a = np.asarray(tau, dtype=np.float64)
        cur_a = np.asarray(current, dtype=np.float64)
        is_1d = nu_a.ndim == 1
        if is_1d:
            a_with = self.acceleration(eta_a, nu_a, tau_a, cur_a)
            a_no = self.acceleration(eta_a, nu_a, tau_a, np.zeros_like(cur_a))
            return (a_with - a_no) @ self._M.T
        a_with = self.acceleration_batch(eta_a, nu_a, tau_a, cur_a)
        a_no = self.acceleration_batch(eta_a, nu_a, tau_a, np.zeros_like(cur_a))
        return (a_with - a_no) @ self._M.T

    def _coriolis_vec(self, p11: float, p22: float, p23: float, nu: np.ndarray) -> np.ndarray:
        """Compute `C(P, nu) @ nu` for shape `(..., 3)`."""
        u = nu[..., 0]
        v = nu[..., 1]
        r = nu[..., 2]
        p2v_p23r = p22 * v + p23 * r
        c1 = -p2v_p23r * r
        c2 = p11 * u * r
        c3 = p2v_p23r * u - p11 * u * v
        return np.stack([c1, c2, c3], axis=-1)

    def _xuu_ittc(self, u_r: np.ndarray) -> np.ndarray:
        """MSS `XuuITTC` quadratic surge drag coefficient (negative)."""
        re = np.maximum(self.lpp * np.abs(u_r) / 1e-6, 1e5)
        cf = 0.075 / (np.log10(re) - 2.0) ** 2
        return -0.5 * self.rho * self._wetted_area * 1.1 * cf

    def _cross_flow_drag(self, v_r: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """MSS 20-strip Hoerner cross-flow drag `(Yh, Nh)`."""
        # Shape broadcast: (..., n_strips)
        v_loc = v_r[..., None] + r[..., None] * self._strip_x
        u_h = np.abs(v_loc) * v_loc
        yh = -self._cf_coeff * np.sum(u_h, axis=-1)
        nh = -self._cf_coeff * np.sum(u_h * self._strip_x, axis=-1)
        return yh, nh

    def acceleration(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Compute 3-DOF body-frame acceleration `[u_dot, v_dot, r_dot]` for 1D `(3,)` vectors."""
        return self.acceleration_batch(
            np.asarray(eta, dtype=np.float64)[None, :],
            np.asarray(nu, dtype=np.float64)[None, :],
            np.asarray(tau, dtype=np.float64)[None, :],
            np.asarray(current, dtype=np.float64)[None, :],
        )[0]

    def acceleration_batch(
        self,
        eta: np.ndarray,
        nu: np.ndarray,
        tau: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Vectorized nonlinear MSS OSV acceleration for shape `(N, 3)`."""
        nu_a = np.asarray(nu, dtype=np.float64)
        tau_a = np.asarray(tau, dtype=np.float64)
        cur_a = np.asarray(current, dtype=np.float64)
        nu_r = nu_a - cur_a

        u_r = nu_r[:, 0]
        v_r = nu_r[:, 1]
        r_r = nu_r[:, 2]

        # 1. Rigid-body + added-mass Coriolis forces
        c_rb = self._coriolis_vec(self._rb11, self._rb22, self._rb23, nu_a)
        c_a = self._coriolis_vec(self._ma11, self._ma22, self._ma23, nu_r)

        # 2. Linear + ITTC-1957 nonlinear surge damping (osv.m formulation)
        d_force = nu_r @ self._D.T
        xuu = self._xuu_ittc(u_r)
        d11_nl = self._D[0, 0] * np.exp(-3.0 * np.abs(u_r)) - xuu * np.abs(u_r)
        d_force[:, 0] = d11_nl * u_r

        # 3. 20-strip Hoerner cross-flow drag on RHS
        yh, nh = self._cross_flow_drag(v_r, r_r)
        tau_cf = np.stack([np.zeros_like(yh), yh, nh], axis=-1)

        rhs = tau_a + tau_cf - c_rb - c_a - d_force
        return rhs @ self._M_inv.T
