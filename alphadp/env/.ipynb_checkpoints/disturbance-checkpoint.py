# -*- coding: utf-8 -*-
"""Encapsulated current, wind, and wave disturbance model."""

import numpy as np
from .utils import ssa


class EnvironmentalDisturbance:
    """Wind + wave disturbance model with environment observations."""

    def __init__(self, config=None, vessel_L=76.2):
        config = {} if config is None else config
        self.L = vessel_L
        self.g = 9.81
        self.enabled = bool(config.get("enable_env_disturbance", True))

        self.rho_air = float(config.get("rho_air", 1.225))
        self.A_front = float(config.get("A_front", 350.0))
        self.A_lateral = float(config.get("A_lateral", 900.0))
        self.x_cp_wind = float(config.get("x_cp_wind", 0.05 * self.L))
        self.y_cp_wind = float(config.get("y_cp_wind", 0.0))
        self.wind_scale = float(config.get("wind_scale", 0.10))
        self.wind_T = float(config.get("wind_T", 40.0))
        self.wind_sigma = float(config.get("wind_sigma", 0.08))
        self.wind_speed_max = float(config.get("wind_speed_max", 8.0))

        self.wave_scale = float(config.get("wave_scale", 0.10))
        self.N_wave = int(config.get("N_wave", 32))
        self.omega_min = float(config.get("omega_min", 0.25))
        self.omega_max = float(config.get("omega_max", 2.50))
        self.jonswap_gamma = float(config.get("jonswap_gamma", 3.3))
        self.wave_drift_coef = float(config.get("wave_drift_coef", 4.0e4))
        self.wave_lf_gain = float(config.get("wave_lf_gain", 0.35))
        self.wave_lpf_T = float(config.get("wave_lpf_T", 25.0))
        self.x_cp_wave = float(config.get("x_cp_wave", 0.15 * self.L))

        clip = config.get("tau_env_clip", [1.0e5, 1.0e5, 3.0e6])
        self.tau_env_clip = np.array(clip, dtype=np.float64)

        self.wind_speed_mean = 0.0
        self.wind_speed = 0.0
        self.wind_dir = 0.0
        self.Hs = 0.0
        self.Tp = 6.0
        self.wave_dir = 0.0
        self.omega = None
        self.wave_amp = None
        self.wave_phase = None
        self.wave_q_lpf = 0.0

    def reset(self, rng, train_mode=True, options=None, config=None):
        options = {} if options is None else options
        config = {} if config is None else config
        self.enabled = bool(options.get("enable_env_disturbance", config.get("enable_env_disturbance", self.enabled)))

        if not self.enabled:
            self.wind_speed_mean = self.wind_speed = self.wind_dir = 0.0
            self.Hs, self.Tp, self.wave_dir = 0.0, 6.0, 0.0
            self.wave_q_lpf = 0.0
            self._init_wave_spectrum(rng)
            return

        if train_mode:
            self.wind_speed_mean = float(options.get("wind_speed_mean", rng.uniform(*config.get("wind_speed_mean_range", [0.0, 5.0]))))
            self.wind_dir = float(options.get("wind_dir", np.deg2rad(rng.uniform(*config.get("wind_dir_range_deg", [-180.0, 180.0])))))
            self.Hs = float(options.get("Hs", rng.uniform(*config.get("Hs_range", [0.10, 0.40]))))
            self.Tp = float(options.get("Tp", rng.uniform(*config.get("Tp_range", [4.0, 8.0]))))
            self.wave_dir = float(options.get("wave_dir", np.deg2rad(rng.uniform(*config.get("wave_dir_range_deg", [-180.0, 180.0])))))
        else:
            self.wind_speed_mean = float(options.get("wind_speed_mean", config.get("eval_wind_speed_mean", 4.0)))
            self.wind_dir = float(options.get("wind_dir", np.deg2rad(config.get("eval_wind_dir_deg", 45.0))))
            self.Hs = float(options.get("Hs", config.get("eval_Hs", 0.30)))
            self.Tp = float(options.get("Tp", config.get("eval_Tp", 6.0)))
            self.wave_dir = float(options.get("wave_dir", np.deg2rad(config.get("eval_wave_dir_deg", 30.0))))

        self.wind_speed = self.wind_speed_mean
        self.wave_q_lpf = 0.0
        self._init_wave_spectrum(rng)

    def _jonswap_spectrum(self, omega, Hs, Tp):
        omega = np.asarray(omega, dtype=np.float64)
        omega_p = 2.0 * np.pi / max(Tp, 1e-6)
        sigma = np.where(omega <= omega_p, 0.07, 0.09)
        r = np.exp(-((omega / omega_p - 1.0) ** 2) / (2.0 * sigma ** 2))
        S0 = self.g ** 2 * omega ** (-5.0) * np.exp(-1.25 * (omega_p / omega) ** 4) * self.jonswap_gamma ** r
        m0_raw = np.trapz(S0, omega)
        m0_target = Hs ** 2 / 16.0
        if m0_raw <= 1e-12 or m0_target <= 1e-12:
            return np.zeros_like(omega)
        return S0 * (m0_target / m0_raw)

    def _init_wave_spectrum(self, rng):
        self.omega = np.linspace(self.omega_min, self.omega_max, self.N_wave)
        domega = self.omega[1] - self.omega[0]
        S = self._jonswap_spectrum(self.omega, self.Hs, self.Tp)
        self.wave_amp = np.sqrt(2.0 * S * domega)
        self.wave_phase = rng.uniform(0.0, 2.0 * np.pi, size=self.N_wave)

    def _update_wind_speed(self, rng, dt):
        if not self.enabled:
            self.wind_speed = 0.0
            return
        noise = self.wind_sigma * np.sqrt(dt) * rng.standard_normal()
        drift = (dt / self.wind_T) * (self.wind_speed_mean - self.wind_speed)
        self.wind_speed = float(np.clip(self.wind_speed + drift + noise, 0.0, self.wind_speed_max))

    @staticmethod
    def _get_rotation_2d(psi):
        return np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]], dtype=np.float64)

    def _get_relative_wind_body(self, eta, nu):
        if not self.enabled:
            return np.zeros(2, dtype=np.float64)
        psi = eta[2]
        R2 = self._get_rotation_2d(psi)
        wind_vel_inertial = self.wind_speed * np.array([np.cos(self.wind_dir), np.sin(self.wind_dir)], dtype=np.float64)
        vessel_vel_inertial = R2 @ np.array([nu[0], nu[1]], dtype=np.float64)
        return (R2.T @ (wind_vel_inertial - vessel_vel_inertial)).astype(np.float64)

    def _get_wave_body_obs(self, eta):
        if not self.enabled:
            return np.zeros(2, dtype=np.float64)
        gamma_wave = ssa(self.wave_dir - eta[2])
        return np.array([self.Hs * np.cos(gamma_wave), self.Hs * np.sin(gamma_wave)], dtype=np.float64)

    def get_env_obs(self, eta, nu):
        return np.concatenate([self._get_relative_wind_body(eta, nu), self._get_wave_body_obs(eta)]).astype(np.float64)

    def _get_tau_wind(self, eta, nu):
        if not self.enabled or self.wind_speed <= 1e-9:
            return np.zeros(3, dtype=np.float64)
        u_rw, v_rw = self._get_relative_wind_body(eta, nu)
        U_rw = np.hypot(u_rw, v_rw)
        if U_rw <= 1e-9:
            return np.zeros(3, dtype=np.float64)
        gamma_w = np.arctan2(v_rw, u_rw)
        c, s = np.cos(gamma_w), np.sin(gamma_w)
        Cx = 0.65 + 0.35 * abs(c)
        Cy = 0.80 + 0.45 * abs(s)
        q = 0.5 * self.rho_air * U_rw ** 2
        X_wind = self.wind_scale * q * self.A_front * Cx * c * abs(c)
        Y_wind = self.wind_scale * q * self.A_lateral * Cy * s * abs(s)
        N_wind = self.x_cp_wind * Y_wind - self.y_cp_wind * X_wind
        return np.array([X_wind, Y_wind, N_wind], dtype=np.float64)

    def _get_wave_elevation(self, t):
        if self.wave_amp is None or self.wave_phase is None:
            return 0.0
        return float(np.sum(self.wave_amp * np.cos(self.omega * t + self.wave_phase)))

    def _get_tau_wave(self, eta, t, dt):
        if not self.enabled or self.Hs <= 1e-9:
            return np.zeros(3, dtype=np.float64)
        zeta = self._get_wave_elevation(t)
        var_zeta = max(self.Hs ** 2 / 16.0, 1e-8)
        q_raw = zeta ** 2 / var_zeta - 1.0
        alpha_lpf = dt / (self.wave_lpf_T + dt)
        self.wave_q_lpf = float(np.clip((1.0 - alpha_lpf) * self.wave_q_lpf + alpha_lpf * q_raw, -0.8, 1.5))
        F_mean = self.wave_drift_coef * self.Hs ** 2
        F_wave = max(self.wave_scale * F_mean * (1.0 + self.wave_lf_gain * self.wave_q_lpf), 0.0)
        gamma_wave = ssa(self.wave_dir - eta[2])
        c, s = np.cos(gamma_wave), np.sin(gamma_wave)
        X_wave = F_wave * c * abs(c)
        Y_wave = F_wave * s * abs(s)
        N_wave = self.x_cp_wave * Y_wave
        return np.array([X_wave, Y_wave, N_wave], dtype=np.float64)

    def step(self, eta, nu, t, dt, rng):
        if not self.enabled:
            zero = np.zeros(3, dtype=np.float64)
            info = self._build_info(zero, zero, zero)
            return zero, info
        self._update_wind_speed(rng, dt)
        tau_wind = self._get_tau_wind(eta, nu)
        tau_wave = self._get_tau_wave(eta, t, dt)
        tau_env = np.clip(tau_wind + tau_wave, -self.tau_env_clip, self.tau_env_clip)
        return tau_env, self._build_info(tau_wind, tau_wave, tau_env, eta, nu)

    def _build_info(self, tau_wind, tau_wave, tau_env, eta=None, nu=None):
        wind_body_obs = np.zeros(2, dtype=np.float64) if eta is None else self._get_relative_wind_body(eta, nu)
        wave_body_obs = np.zeros(2, dtype=np.float64) if eta is None else self._get_wave_body_obs(eta)
        return {
            "tau_wind": tau_wind.copy(),
            "tau_wave": tau_wave.copy(),
            "tau_env": tau_env.copy(),
            "wind_body_obs": wind_body_obs.copy(),
            "wave_body_obs": wave_body_obs.copy(),
            "wind_speed": self.wind_speed,
            "wind_dir": self.wind_dir,
            "Hs": self.Hs,
            "Tp": self.Tp,
            "wave_dir": self.wave_dir,
            "wave_q_lpf": self.wave_q_lpf,
        }
