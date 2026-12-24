"""Unified batched DP simulator combining Vessel, Thrusters, Disturbances, Sensor & EKF."""

from __future__ import annotations

import numpy as np

from alphadp.config import EnvConfig
from alphadp.physics.disturbances import EnvironmentalDisturbanceModel
from alphadp.physics.ekf import MarineDPEKF
from alphadp.physics.math_utils import ssa
from alphadp.physics.mss_vessels import MSSOSVVessel
from alphadp.physics.thrusters import ThrusterSystem


class DPSimulator:
    """High-fidelity batched DP simulator for the fixed 82.8 m nonlinear MSS OSV.

    When `config.disturbance.enabled=False` and `config.ekf.enabled=False`, the
    semi-implicit Euler integration matches the scalar MSS OSV reference dynamics
    to machine precision (< 1e-11).
    """

    def __init__(
        self,
        config: EnvConfig | None = None,
        num_envs: int = 1,
        seed: int = 42,
    ):
        self.config = config if config is not None else EnvConfig()
        self.num_envs = int(num_envs)
        self.dt = float(self.config.dt)
        self.rng = np.random.default_rng(seed)

        self.vessel = MSSOSVVessel()
        self.thrusters = ThrusterSystem()
        self.disturbances = EnvironmentalDisturbanceModel(
            config=self.config.disturbance,
            num_envs=self.num_envs,
            seed=seed + 1000,
        )
        self.ekf = MarineDPEKF(
            config=self.config.ekf,
            wave_tp_default=self.config.disturbance.wave_tp,
            num_envs=self.num_envs,
        )
        self.meas_std = np.asarray(self.config.ekf.measurement_std, dtype=np.float64)

        # True plant states
        self.eta = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.nu = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.n_prop = np.zeros((self.num_envs, self.thrusters.m), dtype=np.float64)
        self.eta_wf = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.eta_meas = np.zeros((self.num_envs, 3), dtype=np.float64)
        self.last_tau_thr = np.zeros((self.num_envs, 3), dtype=np.float64)

    def _sample_measurement(self, idx: np.ndarray, add_noise: bool = True) -> None:
        if add_noise:
            noise = self.meas_std * self.rng.standard_normal((len(idx), 3))
        else:
            noise = 0.0
        meas = self.eta[idx] + self.eta_wf[idx] + noise
        meas[:, 2] = ssa(meas[:, 2])
        self.eta_meas[idx] = meas

    def reset(
        self,
        indices: np.ndarray | None = None,
        eta_init: np.ndarray | None = None,
        nu_init: np.ndarray | None = None,
        n_init: np.ndarray | None = None,
        add_noise: bool = True,
    ) -> None:
        """Reset selected (or all) simulator instances."""
        if indices is None:
            idx = np.arange(self.num_envs)
        else:
            idx = np.asarray(indices, dtype=np.int64)
        if len(idx) == 0:
            return

        self.eta[idx] = 0.0 if eta_init is None else np.asarray(eta_init, dtype=np.float64)
        self.eta[idx, 2] = ssa(self.eta[idx, 2])
        self.nu[idx] = 0.0 if nu_init is None else np.asarray(nu_init, dtype=np.float64)
        self.n_prop[idx] = (
            0.0
            if n_init is None
            else np.clip(np.asarray(n_init, dtype=np.float64), -self.thrusters.n_max, self.thrusters.n_max)
        )
        self.eta_wf[idx] = 0.0
        self.last_tau_thr[idx] = 0.0
        self.disturbances.reset(idx, rng=self.rng)
        self._sample_measurement(idx, add_noise=add_noise)
        self.ekf.reset(idx, eta_init=self.eta_meas[idx])

    def get_feedback(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return state feedback (eta_est, nu_est, accel_body_est) for the controller."""
        if self.config.ekf.enabled:
            return self.ekf.eta_hat, self.ekf.nu_hat, self.ekf.accel_body_hat
        return (
            self.eta_meas.copy(),
            self.nu.copy(),
            np.zeros((self.num_envs, 3), dtype=np.float64),
        )

    def step(
        self,
        action: np.ndarray,
        add_noise: bool = True,
        update_ekf: bool = True,
        return_diagnostics: bool = False,
    ) -> tuple[np.ndarray, dict | None]:
        """Advance physics, disturbances, sensors, and EKF by one DT step."""
        action_arr = np.asarray(action, dtype=np.float64)
        if action_arr.ndim == 1:
            action_arr = action_arr[None, :]
        action_clipped, n_cmd = self.thrusters.action_to_rpm(action_arr)

        # 1. Thruster actual forces from current RPM
        self.n_prop = np.clip(self.n_prop, -self.thrusters.n_max, self.thrusters.n_max)
        thr_forces, tau_thr = self.thrusters.thrust_from_rpm(self.n_prop)
        self.last_tau_thr = tau_thr

        # 2. Environmental disturbances (Wind, Wave 1st/2nd order, Current)
        tau_wind, tau_wave2, nu_current, eta_wf = self.disturbances.step(
            self.eta[:, 2], self.nu, self.dt, rng=self.rng
        )
        self.eta_wf = eta_wf
        tau_total = tau_thr + tau_wind + tau_wave2

        # 3. Semi-implicit Euler vessel dynamics integration (exact baseline order)
        if return_diagnostics:
            eta_pre = self.eta.copy()
            nu_pre = self.nu.copy()
        nu_dot = self.vessel.acceleration_batch(self.eta, self.nu, tau_total, nu_current)
        self.nu = self.nu + self.dt * nu_dot

        psi_old = self.eta[:, 2].copy()
        cpsi = np.cos(psi_old)
        spsi = np.sin(psi_old)
        self.eta[:, 0] += self.dt * (cpsi * self.nu[:, 0] - spsi * self.nu[:, 1])
        self.eta[:, 1] += self.dt * (spsi * self.nu[:, 0] + cpsi * self.nu[:, 1])
        self.eta[:, 2] = ssa(psi_old + self.dt * self.nu[:, 2])

        # 4. First-order thruster lag dynamics
        self.n_prop = self.thrusters.step_rpm(self.n_prop, n_cmd, self.dt)

        # 5. Sensor measurement (true LF + 1st-order WF + GNSS/gyro noise)
        self._sample_measurement(np.arange(self.num_envs), add_noise=add_noise)

        # 6. Model-free kinematic EKF observer step
        if self.config.ekf.enabled and update_ekf:
            self.ekf.step(self.eta_meas, self.dt)

        if not return_diagnostics:
            return action_clipped, None

        # Exact nonlinear equivalent current load from acceleration difference at pre-integration state
        nu_dot_no_curr = self.vessel.acceleration_batch(
            eta_pre, nu_pre, tau_total, np.zeros_like(nu_current)
        )
        tau_curr_eq = (nu_dot - nu_dot_no_curr) @ self.vessel.M.T
        tau_env_true_body = tau_wind + tau_wave2 + tau_curr_eq
        # True inertial acceleration expressed in body frame: R(psi)^T @ eta_ddot = nu_dot + S(r) @ nu
        accel_body_true = nu_dot.copy()
        accel_body_true[:, 0] -= nu_pre[:, 2] * nu_pre[:, 1]
        accel_body_true[:, 1] += nu_pre[:, 2] * nu_pre[:, 0]

        diag = {
            "eta_true": self.eta.copy(),
            "nu_true": self.nu.copy(),
            "eta_wf_true": self.eta_wf.copy(),
            "eta_meas": self.eta_meas.copy(),
            "eta_ekf": self.ekf.eta_hat if self.config.ekf.enabled else self.eta_meas.copy(),
            "nu_ekf": self.ekf.nu_hat if self.config.ekf.enabled else self.nu.copy(),
            "eta_wf_ekf": self.ekf.eta_wf_hat if self.config.ekf.enabled else np.zeros_like(self.eta),
            "accel_ned_ekf": self.ekf.accel_ned_hat if self.config.ekf.enabled else np.zeros_like(self.eta),
            "accel_body_ekf": self.ekf.accel_body_hat if self.config.ekf.enabled else np.zeros_like(self.eta),
            "accel_body_true": accel_body_true,
            "n_actual": self.n_prop.copy(),
            "n_command": n_cmd.copy(),
            "thr_forces": thr_forces.copy(),
            "tau_thr": tau_thr.copy(),
            "tau_wind": tau_wind.copy(),
            "tau_wave2": tau_wave2.copy(),
            "tau_curr_eq": tau_curr_eq.copy(),
            "tau_env_true_body": tau_env_true_body.copy(),
            "nu_current": nu_current.copy(),
            "wind_speed": self.disturbances.wind_speed_inst.copy(),
            "wind_dir_deg": np.rad2deg(self.disturbances.wind_dir_inst),
            "current_speed": self.disturbances.current_speed_inst.copy(),
            "current_dir_deg": np.rad2deg(self.disturbances.current_dir_inst),
            "wave_hs": self.disturbances.wave_hs.copy(),
            "wave_dir_deg": np.rad2deg(self.disturbances.wave_dir_mean),
        }
        return action_clipped, diag
