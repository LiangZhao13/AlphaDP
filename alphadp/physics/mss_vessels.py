"""Authentic 82.8 m nonlinear Offshore Supply Vessel model from Thor I. Fossen's MSS Toolbox.

References:
  - MSS `CRAFT/SHIP/models/osv.m` & `CRAFT/SHIP/SIMosv.m`
  - MSS `HYDRO/vessels_capytaine/supply/supply.mat` (Capytaine BEM zero-frequency added mass)
  - MSS `LIBRARY/modeling/XuuITTC.m` (ITTC-1957 quadratic surge drag)
  - MSS `LIBRARY/modeling/crossFlowDrag.m` (20-strip Hoerner cross-flow drag)
  - Fossen, T. I. (2027). *Handbook of Marine Craft Hydrodynamics and Motion Control*, 3rd ed.
"""

from __future__ import annotations

import math

import numpy as np

from alphadp.config import DisturbanceConfig, EKFConfig, EnvConfig, ThrusterConfig, VesselConfig
from alphadp.physics.vessel import BaseVessel


class MSSOSVVessel(BaseVessel):
    """Nonlinear 3-DOF 82.8 m Offshore Supply Vessel (MSS Toolbox `osv.m` / `supply.mat`).

    Dynamics in the body-fixed coordinate origin (CO, midships on design waterline):

        M * nu_dot + C_RB(nu) * nu + C_A(nu_r) * nu_r + D_nl(u_r) * nu_r = tau + tau_crossflow

    Includes:
      - Rigid-body + Capytaine zero-frequency added mass shifted from CG (`x_g = -5.386 m`) to CO.
      - Nonlinear rigid-body and added-mass Coriolis-centripetal coupling.
      - ITTC-1957 quadratic surge drag (`XuuITTC`) blended with low-frequency linear damping.
      - 20-strip Hoerner cross-flow drag (`crossFlowDrag`, `Cd_2D = 0.80` for `B/T = 3.2`).
    """

    def __init__(
        self,
        config: VesselConfig | None = None,
        t_126: tuple[float, float, float] | None = None,
        cd_2d: float | None = None,
        n_strips: int | None = None,
    ):
        cfg = VesselConfig.from_dict(config.to_dict()) if config is not None else VesselConfig()
        if t_126 is not None:
            cfg.t_126 = (float(t_126[0]), float(t_126[1]), float(t_126[2]))
        if cd_2d is not None:
            cfg.cd_2d = float(cd_2d)
        if n_strips is not None:
            cfg.n_strips = int(n_strips)

        self.config = cfg
        self.lpp = float(cfg.length)
        self.beam = float(cfg.beam)
        self.draft = float(cfg.draft)
        self.mass = float(cfg.mass)
        self.rho = float(cfg.rho)
        self.c_b = float(cfg.c_b)
        self.x_g = float(cfg.x_g)
        self.cd_2d = float(cfg.cd_2d)
        self.n_strips = int(cfg.n_strips)

        # Baseline MSS `supply.mat` scaling ratios (1.0 for default 82.8 m OSV)
        m0 = 6_362_208.5
        l0 = 82.8
        m_ratio = self.mass / m0
        l_ratio = self.lpp / l0
        ml_ratio = m_ratio * l_ratio
        ml2_ratio = m_ratio * (l_ratio * l_ratio)

        # Rigid-body inertia at CG (3-DOF: surge, sway, yaw) from supply.mat MRB[0,1,5]
        mrb_cg = np.array(
            [
                [6.3622085e6 * m_ratio, 0.0, 0.0],
                [0.0, 6.3622085e6 * m_ratio, 0.0],
                [0.0, 0.0, 2.72614272e9 * ml2_ratio],
            ],
            dtype=np.float64,
        )
        # Zero-frequency added mass at CG from supply.mat A(w=0)[0,1,5], port-starboard symmetric
        ma_cg = np.array(
            [
                [4.39143922e5 * m_ratio, 0.0, 0.0],
                [0.0, 4.42190867e6 * m_ratio, 8.04994655e6 * ml_ratio],
                [0.0, 8.04994655e6 * ml_ratio, 1.36113066e9 * ml2_ratio],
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


def mss_osv_thruster_config(alpha_fixed_deg: tuple[float, float] = (-60.0, 60.0)) -> ThrusterConfig:
    """Return the 4-thruster configuration from MSS `osv.m` / `SIMosv.m`.

    - Thrusters 1 & 2: Bow tunnel thrusters (`K_max = 400 kN`, `n_max = 140 RPM`, `l_x = 37, 35 m`)
    - Thruster 3: Port stern azimuth fixed at `alpha_fixed_deg[0]` (`K_max = 420 kN`, `n_max = 150 RPM`, `(-41.4, 7.0) m`)
    - Thruster 4: Starboard stern azimuth fixed at `alpha_fixed_deg[1]` (`K_max = 655 kN`, `n_max = 200 RPM`, `(-41.4, -7.0) m`)
    """
    k_max = (400e3, 400e3, 420e3, 655e3)
    n_max = (140.0, 140.0, 150.0, 200.0)
    k_thr = tuple(km / (nm * nm) for km, nm in zip(k_max, n_max))
    a1 = math.radians(float(alpha_fixed_deg[0]))
    a2 = math.radians(float(alpha_fixed_deg[1]))
    return ThrusterConfig(
        types=("T", "T", a1, a2),
        l_x=(37.0, 35.0, -41.4, -41.4),
        l_y=(0.0, 0.0, 7.0, -7.0),
        k_thr=k_thr,
        n_max=n_max,
        t_n=1.0,
    )


def mss_osv_env_config(
    disturbance: DisturbanceConfig | str = "training_random",
    ekf: EKFConfig | bool = True,
) -> EnvConfig:
    """Build a ready-to-use `EnvConfig` for the 82.8 m nonlinear MSS OSV (`obs_dim=20, act_dim=4`)."""
    vessel = MSSOSVVessel()
    if isinstance(disturbance, str):
        key = disturbance.strip().lower()
        if key == "calm":
            dist_cfg = DisturbanceConfig.calm()
        elif key == "moderate":
            dist_cfg = DisturbanceConfig.moderate()
        elif key == "rough":
            dist_cfg = DisturbanceConfig.rough()
        elif key in ("training_random", "random", "default"):
            dist_cfg = DisturbanceConfig.training_random()
        else:
            raise ValueError(
                f"Unknown disturbance preset '{disturbance}'. Use calm/moderate/rough/training_random."
            )
    else:
        dist_cfg = DisturbanceConfig.from_dict(disturbance.to_dict())

    if isinstance(ekf, bool):
        ekf_cfg = EKFConfig(enabled=ekf, wave_filtering=ekf)
    else:
        ekf_cfg = EKFConfig.from_dict(ekf.to_dict())

    return EnvConfig(
        vessel=vessel.config,
        thrusters=mss_osv_thruster_config(),
        disturbance=dist_cfg,
        ekf=ekf_cfg,
    )
