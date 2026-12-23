"""High-fidelity Wind, Wave (1st- and 2nd-order), and Ocean Current disturbance model."""

from __future__ import annotations

import numpy as np

from alphadp.config import DisturbanceConfig, VesselConfig
from alphadp.physics.math_utils import ssa


class EnvironmentalDisturbanceModel:
    """Batched environmental disturbance generator for 3-DOF marine DP simulation.

    Models:
      1. Wind: Blendermann-style OSV aerodynamics with Gauss-Markov gusts & direction wander.
      2. Waves:
         - 1st-order wave-frequency (WF) motion via 2nd-order linear spectrum filter.
         - 2nd-order mean + slowly-varying drift forces with bounded Gauss-Markov modulation.
      3. Ocean current: Gauss-Markov slowly-varying uniform current in NED.
    """

    def __init__(
        self,
        vessel_config: VesselConfig,
        config: DisturbanceConfig | None = None,
        num_envs: int = 1,
        seed: int = 42,
    ):
        self.vessel = vessel_config
        self.config = config if config is not None else DisturbanceConfig.moderate()
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)

        # Per-env mean sea-state parameters (may be randomized on reset)
        self.wind_speed_mean = np.full(self.num_envs, self.config.wind_speed, dtype=np.float64)
        self.wind_dir_mean = np.full(self.num_envs, np.deg2rad(self.config.wind_dir_deg), dtype=np.float64)
        self.wave_hs = np.full(self.num_envs, self.config.wave_hs, dtype=np.float64)
        self.wave_tp = np.full(self.num_envs, max(self.config.wave_tp, 1.0), dtype=np.float64)
        self.wave_dir_mean = np.full(self.num_envs, np.deg2rad(self.config.wave_dir_deg), dtype=np.float64)
        self.current_speed_mean = np.full(self.num_envs, self.config.current_speed, dtype=np.float64)
        self.current_dir_mean = np.full(self.num_envs, np.deg2rad(self.config.current_dir_deg), dtype=np.float64)

        # Dynamic stochastic states
        self.wind_gust = np.zeros(self.num_envs, dtype=np.float64)
        self.wind_dir_delta = np.zeros(self.num_envs, dtype=np.float64)
        self.wave_xi = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.wave_eta = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.wave_drift_delta = np.zeros(self.num_envs, dtype=np.float64)
        self.current_speed_delta = np.zeros(self.num_envs, dtype=np.float64)
        self.current_dir_delta = np.zeros(self.num_envs, dtype=np.float64)

        # Cached instantaneous values for diagnostics/logging
        self.wind_speed_inst = self.wind_speed_mean.copy()
        self.wind_dir_inst = self.wind_dir_mean.copy()
        self.current_speed_inst = self.current_speed_mean.copy()
        self.current_dir_inst = self.current_dir_mean.copy()
        self.last_tau_wind = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.last_tau_wave2 = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.last_nu_current = np.zeros((self.num_envs, 3), dtype=np.float64)

    def reset(self, indices: np.ndarray | None = None, rng: np.random.Generator | None = None) -> None:
        """Reset disturbance states (and optionally sample domain-randomized sea states)."""
        r = rng if rng is not None else self.rng
        if indices is None:
            idx = np.arange(self.num_envs)
        else:
            idx = np.asarray(indices, dtype=np.int64)
        n = len(idx)
        if n == 0:
            return

        cfg = self.config
        if cfg.enabled and cfg.randomize_on_reset:
            self.wind_speed_mean[idx] = r.uniform(cfg.wind_speed_range[0], cfg.wind_speed_range[1], size=n)
            self.wind_dir_mean[idx] = r.uniform(-np.pi, np.pi, size=n)
            self.wave_hs[idx] = r.uniform(cfg.wave_hs_range[0], cfg.wave_hs_range[1], size=n)
            self.wave_tp[idx] = np.maximum(
                r.uniform(cfg.wave_tp_range[0], cfg.wave_tp_range[1], size=n), 1.0
            )
            self.wave_dir_mean[idx] = r.uniform(-np.pi, np.pi, size=n)
            self.current_speed_mean[idx] = r.uniform(
                cfg.current_speed_range[0], cfg.current_speed_range[1], size=n
            )
            self.current_dir_mean[idx] = r.uniform(-np.pi, np.pi, size=n)
        else:
            self.wind_speed_mean[idx] = cfg.wind_speed
            self.wind_dir_mean[idx] = np.deg2rad(cfg.wind_dir_deg)
            self.wave_hs[idx] = cfg.wave_hs
            self.wave_tp[idx] = max(cfg.wave_tp, 1.0)
            self.wave_dir_mean[idx] = np.deg2rad(cfg.wave_dir_deg)
            self.current_speed_mean[idx] = cfg.current_speed
            self.current_dir_mean[idx] = np.deg2rad(cfg.current_dir_deg)

        self.wind_gust[idx] = 0.0
        self.wind_dir_delta[idx] = 0.0
        self.wave_xi[idx] = 0.0
        self.wave_eta[idx] = 0.0
        self.wave_drift_delta[idx] = 0.0
        self.current_speed_delta[idx] = 0.0
        self.current_dir_delta[idx] = 0.0

        self.wind_speed_inst[idx] = self.wind_speed_mean[idx]
        self.wind_dir_inst[idx] = self.wind_dir_mean[idx]
        self.current_speed_inst[idx] = self.current_speed_mean[idx]
        self.current_dir_inst[idx] = self.current_dir_mean[idx]
        self.last_tau_wind[idx] = 0.0
        self.last_tau_wave2[idx] = 0.0
        self.last_nu_current[idx] = 0.0

    def _ou_step(self, state: np.ndarray, tau: float, sigma: np.ndarray | float, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Exact Ornstein-Uhlenbeck (Gauss-Markov) discrete update."""
        if tau <= 0.0:
            return np.zeros_like(state)
        alpha = np.exp(-dt / tau)
        noise_scale = np.sqrt(np.maximum(1.0 - alpha * alpha, 0.0)) * sigma
        return alpha * state + noise_scale * rng.standard_normal(state.shape)

    def _compute_wind_forces(self, psi: np.ndarray, nu: np.ndarray) -> np.ndarray:
        cfg = self.config
        V_w = np.maximum(0.0, self.wind_speed_inst)
        beta_w = self.wind_dir_inst

        # Relative wind velocity of vessel with respect to air (body frame)
        rel_angle = beta_w - psi
        u_rw = nu[:, 0] - V_w * np.cos(rel_angle)
        v_rw = nu[:, 1] - V_w * np.sin(rel_angle)
        V_rw_sq = u_rw * u_rw + v_rw * v_rw
        gamma_rw = np.arctan2(-v_rw, u_rw)

        cos_g = np.cos(gamma_rw)
        sin_g = np.sin(gamma_rw)
        # Smooth interpolation between head-wind and stern-wind longitudinal drag coefficients
        c_x_eff = np.where(cos_g >= 0.0, cfg.c_x_head, cfg.c_x_stern)
        C_X = -c_x_eff * cos_g
        C_Y = cfg.c_y * sin_g
        C_N = cfg.c_n * np.sin(2.0 * gamma_rw) + (self.vessel.s_l / self.vessel.length) * C_Y

        q_w = 0.5 * cfg.rho_air * V_rw_sq
        tau_x = q_w * self.vessel.a_fw * C_X
        tau_y = q_w * self.vessel.a_lw * C_Y
        tau_n = q_w * self.vessel.a_lw * self.vessel.length * C_N
        return np.column_stack([tau_x, tau_y, tau_n])

    def _compute_wave_drift_forces(self, psi: np.ndarray) -> np.ndarray:
        cfg = self.config
        if not cfg.enable_wave_drift:
            return np.zeros((self.num_envs, 3), dtype=np.float64)

        Hs = np.maximum(0.0, self.wave_hs)
        gamma = self.wave_dir_mean - psi
        envelope = np.clip(1.0 + self.wave_drift_delta, 0.4, 1.8)
        base = 0.5 * cfg.rho_water * self.vessel.g * (Hs * Hs) * envelope

        L = self.vessel.length
        B = self.vessel.beam
        tau_x = base * B * (0.05 * np.cos(gamma))
        tau_y = base * L * (0.06 * np.sin(gamma))
        tau_n = base * (L * L) * (0.008 * np.sin(2.0 * gamma))
        return np.column_stack([tau_x, tau_y, tau_n])

    def _compute_current_body_vel(self, psi: np.ndarray) -> np.ndarray:
        V_c = np.maximum(0.0, self.current_speed_inst)
        angle_diff = self.current_dir_inst - psi
        return np.column_stack(
            [
                V_c * np.cos(angle_diff),
                V_c * np.sin(angle_diff),
                np.zeros(self.num_envs, dtype=np.float64),
            ]
        )

    def step(
        self,
        psi: np.ndarray,
        nu: np.ndarray,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance stochastic disturbances by `dt` and evaluate forces/motions.

        Returns:
            tau_wind:    (N, 3) body-frame wind force/moment [N, N, N*m]
            tau_wave2:   (N, 3) body-frame 2nd-order wave drift force/moment [N, N, N*m]
            nu_current:  (N, 3) body-frame current velocity [m/s, m/s, rad/s]
            eta_wf:      (N, 3) NED 1st-order wave-frequency motion [m, m, rad]
        """
        r = rng if rng is not None else self.rng
        cfg = self.config

        if not cfg.enabled:
            zeros = np.zeros((self.num_envs, 3), dtype=np.float64)
            self.last_tau_wind = zeros.copy()
            self.last_tau_wave2 = zeros.copy()
            self.last_nu_current = zeros.copy()
            return zeros, zeros.copy(), zeros.copy(), zeros.copy()

        # 1. Wind stochastic update
        gust_sigma = cfg.wind_gust_intensity * self.wind_speed_mean
        self.wind_gust = self._ou_step(self.wind_gust, cfg.wind_gust_tau, gust_sigma, dt, r)
        self.wind_dir_delta = self._ou_step(
            self.wind_dir_delta, cfg.wind_dir_tau, np.deg2rad(cfg.wind_dir_std_deg), dt, r
        )
        self.wind_speed_inst = np.maximum(0.0, self.wind_speed_mean + self.wind_gust)
        self.wind_dir_inst = ssa(self.wind_dir_mean + self.wind_dir_delta)
        tau_wind = self._compute_wind_forces(psi, nu)

        # 2. Wave 2nd-order drift envelope update
        self.wave_drift_delta = np.clip(
            self._ou_step(self.wave_drift_delta, cfg.wave_drift_tau, cfg.wave_drift_variation, dt, r),
            -0.6,
            0.8,
        )
        tau_wave2 = self._compute_wave_drift_forces(psi)

        # 3. Wave 1st-order WF motion (2nd-order linear wave spectrum filter)
        if cfg.enable_wf_motion:
            omega0 = 2.0 * np.pi / self.wave_tp
            zeta = cfg.wave_damping
            Hs = np.maximum(0.0, self.wave_hs)
            gamma = self.wave_dir_mean - psi

            # Directional RAO-scaled steady-state std per DOF [m, m, rad]
            sigma_n = (0.18 * np.abs(np.cos(self.wave_dir_mean)) + 0.05) * Hs
            sigma_e = (0.18 * np.abs(np.sin(self.wave_dir_mean)) + 0.05) * Hs
            sigma_psi = (np.deg2rad(0.45) * np.abs(np.sin(gamma)) + np.deg2rad(0.15)) * Hs
            sigma_wf = np.column_stack([sigma_n, sigma_e, sigma_psi])

            # Continuous Lyapunov gain so steady-state std(wave_eta) == sigma_wf
            k_w = sigma_wf * np.sqrt(4.0 * zeta * omega0[:, None])
            dW = np.sqrt(dt) * r.standard_normal((self.num_envs, 3))

            w0_col = omega0[:, None]
            xi_dot = self.wave_eta
            eta_dot = -(w0_col * w0_col) * self.wave_xi - 2.0 * zeta * w0_col * self.wave_eta
            self.wave_eta = self.wave_eta + dt * eta_dot + k_w * dW
            self.wave_xi = self.wave_xi + dt * xi_dot
            eta_wf = self.wave_eta.copy()
        else:
            self.wave_xi.fill(0.0)
            self.wave_eta.fill(0.0)
            eta_wf = np.zeros((self.num_envs, 3), dtype=np.float64)

        # 4. Current stochastic update
        self.current_speed_delta = self._ou_step(
            self.current_speed_delta, cfg.current_tau, cfg.current_speed_std, dt, r
        )
        self.current_dir_delta = self._ou_step(
            self.current_dir_delta, cfg.current_tau, np.deg2rad(cfg.current_dir_std_deg), dt, r
        )
        self.current_speed_inst = np.maximum(0.0, self.current_speed_mean + self.current_speed_delta)
        self.current_dir_inst = ssa(self.current_dir_mean + self.current_dir_delta)
        nu_current = self._compute_current_body_vel(psi)

        self.last_tau_wind = tau_wind
        self.last_tau_wave2 = tau_wave2
        self.last_nu_current = nu_current
        return tau_wind, tau_wave2, nu_current, eta_wf
