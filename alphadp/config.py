"""Configuration dataclasses for AlphaDP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any, Tuple


@dataclass(frozen=True)
class _VesselSpec:
    """Immutable 3-DOF nonlinear Fossen MSS Toolbox OSV parameters (Lpp = 82.8 m).

    Matches the 82.8 m Offshore Supply Vessel (`osv.m` / `supply.mat`) from
    Thor I. Fossen's MSS Toolbox with Capytaine zero-frequency added mass,
    ITTC-1957 quadratic surge drag, and 20-strip Hoerner cross-flow drag.
    """

    length: float = 82.8
    beam: float = 19.2
    draft: float = 6.0
    mass: float = 6_362_208.5
    rho: float = 1025.0
    g: float = 9.81
    c_b: float = 0.6488815541592662
    x_g: float = -5.3859196

    # Estimated projected wind areas for OSV superstructure
    a_fw: float = 260.0  # Frontal projected wind area [m^2]
    a_lw: float = 780.0  # Lateral projected wind area [m^2]
    s_l: float = 9.0     # Longitudinal centroid of lateral area forward of midship [m]

    # Nonlinear hydrodynamic damping parameters (MSS `osv.m`)
    t_126: Tuple[float, float, float] = (60.0, 30.0, 18.0)
    cd_2d: float = 0.80
    n_strips: int = 20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _ThrusterSpec:
    """Immutable 4-thruster MSS OSV layout (2 bow tunnel + 2 stern azimuth at ±60°)."""

    types: Tuple[str | float, ...] = ("T", "T", -math.pi / 3.0, math.pi / 3.0)
    l_x: Tuple[float, ...] = (37.0, 35.0, -41.4, -41.4)
    l_y: Tuple[float, ...] = (0.0, 0.0, 7.0, -7.0)
    k_thr: Tuple[float, ...] = (
        400e3 / (140.0 ** 2),
        400e3 / (140.0 ** 2),
        420e3 / (150.0 ** 2),
        655e3 / (200.0 ** 2),
    )
    n_max: Tuple[float, ...] = (140.0, 140.0, 150.0, 200.0)
    t_n: float = 1.0  # First-order RPM lag time constant [s]

    @property
    def num_thrusters(self) -> int:
        return len(self.types)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MSS_OSV_VESSEL_SPEC = _VesselSpec()
MSS_OSV_THRUSTER_SPEC = _ThrusterSpec()


@dataclass
class DisturbanceConfig:
    """Wind, 1st/2nd-order Wave, and Ocean Current disturbance configuration.

    Direction convention (all angles in degrees, North=0, East=90):
      - `wind_dir_deg`: direction wind is blowing TOWARDS.
      - `wave_dir_deg`: direction waves are propagating TOWARDS.
      - `current_dir_deg`: direction current is flowing TOWARDS.
    """

    enabled: bool = True

    # Wind (Blendermann-style OSV aerodynamics + Gauss-Markov gusts)
    wind_speed: float = 8.0           # Mean wind speed [m/s]
    wind_dir_deg: float = 30.0        # Mean wind direction (towards) [deg]
    wind_gust_intensity: float = 0.12 # Relative gust std fraction of wind_speed
    wind_gust_tau: float = 10.0       # Gust correlation time [s]
    wind_dir_std_deg: float = 5.0     # Wind direction wander std [deg]
    wind_dir_tau: float = 60.0        # Wind direction wander time constant [s]
    rho_air: float = 1.225            # Air density [kg/m^3]
    c_x_head: float = 0.70            # Head-wind surge drag coefficient
    c_x_stern: float = 0.60           # Following-wind surge drag coefficient
    c_y: float = 0.85                 # Beam-wind sway drag coefficient
    c_n: float = 0.12                 # Yaw wind moment coefficient

    # Wave (1st-order WF motion + 2nd-order mean/slowly-varying drift)
    wave_hs: float = 1.5              # Significant wave height [m]
    wave_tp: float = 7.5              # Peak wave period [s]
    wave_dir_deg: float = 45.0        # Mean wave direction (towards) [deg]
    wave_damping: float = 0.10        # Linear wave filter relative damping
    wave_drift_variation: float = 0.25 # Slowly-varying drift envelope std
    wave_drift_tau: float = 15.0      # Drift envelope correlation time [s]
    rho_water: float = 1025.0         # Seawater density [kg/m^3]
    enable_wf_motion: bool = True     # Add 1st-order wave-frequency motion to sensor
    enable_wave_drift: bool = True    # Add 2nd-order mean + slow wave drift forces

    # Current (Gauss-Markov slowly-varying uniform ocean current)
    current_speed: float = 0.35       # Mean current speed [m/s]
    current_dir_deg: float = 60.0     # Mean current direction (towards) [deg]
    current_speed_std: float = 0.03   # Current speed fluctuation std [m/s]
    current_dir_std_deg: float = 4.0  # Current direction fluctuation std [deg]
    current_tau: float = 60.0         # Current correlation time [s]

    # Optional domain randomization on env reset
    randomize_on_reset: bool = False
    wind_speed_range: Tuple[float, float] = (0.0, 10.0)
    wave_hs_range: Tuple[float, float] = (0.0, 2.0)
    wave_tp_range: Tuple[float, float] = (6.0, 10.0)
    current_speed_range: Tuple[float, float] = (0.0, 0.45)

    @classmethod
    def calm(cls) -> "DisturbanceConfig":
        """Zero-disturbance preset matching the original baseline notebook."""
        return cls(
            enabled=False,
            wind_speed=0.0,
            wind_gust_intensity=0.0,
            wind_dir_std_deg=0.0,
            wave_hs=0.0,
            wave_drift_variation=0.0,
            enable_wf_motion=False,
            enable_wave_drift=False,
            current_speed=0.0,
            current_speed_std=0.0,
            current_dir_std_deg=0.0,
            randomize_on_reset=False,
        )

    @classmethod
    def moderate(cls) -> "DisturbanceConfig":
        """Default moderate offshore sea-state (Beaufort ~4-5)."""
        return cls(enabled=True)

    @classmethod
    def rough(cls) -> "DisturbanceConfig":
        """Rough offshore sea-state for stress testing."""
        return cls(
            enabled=True,
            wind_speed=14.0,
            wind_dir_deg=35.0,
            wind_gust_intensity=0.16,
            wave_hs=2.8,
            wave_tp=9.0,
            wave_dir_deg=50.0,
            current_speed=0.60,
            current_dir_deg=65.0,
            randomize_on_reset=False,
        )

    @classmethod
    def training_random(cls) -> "DisturbanceConfig":
        """Moderate preset with domain randomization enabled on reset."""
        return cls(
            enabled=True,
            randomize_on_reset=True,
            wind_speed_range=(0.0, 10.0),
            wave_hs_range=(0.0, 2.0),
            wave_tp_range=(6.0, 10.0),
            current_speed_range=(0.0, 0.45),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DisturbanceConfig":
        d = dict(data)
        for key in ("wind_speed_range", "wave_hs_range", "wave_tp_range", "current_speed_range"):
            if key in d:
                d[key] = tuple(float(v) for v in d[key])
        return cls(**d)


@dataclass
class EKFConfig:
    """15-state model-free kinematic Marine DP EKF observer configuration.

    Combines a 2nd-order linear wave filter with a rigid-body kinematic
    Singer-acceleration model with zero dependence on vessel hydrodynamic
    matrices (`M`, `D`) or thruster allocation forces.
    """

    enabled: bool = True
    wave_filtering: bool = True
    wave_omega0: float | None = None  # Auto-derived from 2*pi/wave_tp if None
    wave_lambda: float = 0.10
    accel_time_constant: float = 15.0
    measurement_std: Tuple[float, float, float] = (0.01, 0.01, 0.0001)
    q_wave: Tuple[float, float, float] = (0.18, 0.18, 0.006)
    q_nu: Tuple[float, float, float] = (0.15, 0.15, 0.015)
    q_accel: Tuple[float, float, float] = (0.015, 0.015, 0.003)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EKFConfig":
        valid_names = {f.name for f in fields(cls)}
        d = {k: v for k, v in data.items() if k in valid_names and (v is not None or k == "wave_omega0")}
        for key in ("measurement_std", "q_wave", "q_nu", "q_accel"):
            if key in d and d[key] is not None:
                d[key] = tuple(float(v) for v in d[key])
        return cls(**d)


@dataclass
class RewardConfig:
    """Dense DP reward weights (proven to converge across PPO/TD3/SAC/DDPG/TQC)."""

    pos_lin_coef: float = 0.18
    pos_exp_coef: float = 0.30
    pos_exp_scale: float = 1.0
    yaw_lin_coef: float = 0.80
    yaw_exp_coef: float = 0.25
    yaw_exp_scale: float = 0.15
    progress_pos_coef: float = 0.80
    progress_yaw_coef: float = 2.00
    hold_coef: float = 0.60
    hold_pos_scale: float = 0.6
    hold_yaw_scale_deg: float = 4.0
    hold_v_lin_scale: float = 0.3
    hold_v_yaw_scale: float = 0.03
    vel_lin_coef: float = 0.05
    vel_yaw_coef: float = 0.50
    energy_coef: float = 0.04
    smooth_coef: float = 0.05
    termination_penalty: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewardConfig":
        return cls(**data)


@dataclass
class ReferenceModelConfig:
    """Model-free 3rd-order critically damped DP reference model configuration.

    Parameterized directly by configurable engineering limits (natural
    frequencies, maximum velocities, and maximum accelerations) with zero
    dependence on vessel hydrodynamic matrices (`M`, `D`) or thruster geometry.
    """

    enabled: bool = True
    wn_xy: float = 0.199                     # Translational natural frequency [rad/s]
    wn_psi: float = 0.201                    # Heading natural frequency [rad/s]
    v_max_xy: float = 0.80                   # Maximum translational speed [m/s]
    v_max_psi: float = math.radians(4.0)     # Maximum yaw rate [rad/s] (4.0 deg/s)
    a_max_xy: float = 0.0474                 # Maximum translational acceleration [m/s^2]
    a_max_psi: float = math.radians(0.465)   # Maximum yaw acceleration [rad/s^2] (0.465 deg/s^2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceModelConfig":
        valid_names = {f.name for f in fields(cls)}
        d = {k: v for k, v in data.items() if k in valid_names and v is not None}
        return cls(**d)


@dataclass
class EnvConfig:
    """Full AlphaDP environment configuration for the fixed 82.8 m nonlinear MSS OSV."""

    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig.training_random)
    ekf: EKFConfig = field(default_factory=EKFConfig)
    reference_model: ReferenceModelConfig = field(default_factory=ReferenceModelConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    dt: float = 0.1
    action_repeat: int = 5
    max_control_steps: int = 100
    include_ref_vel_in_obs: bool = True
    include_bias_in_obs: bool = True

    # Safety termination bounds during training
    max_dist_m: float = 25.0
    max_lin_vel_mps: float = 4.0
    max_yaw_vel_radps: float = 0.4

    @property
    def vessel(self) -> _VesselSpec:
        return MSS_OSV_VESSEL_SPEC

    @property
    def thrusters(self) -> _ThrusterSpec:
        return MSS_OSV_THRUSTER_SPEC

    @property
    def control_dt(self) -> float:
        return self.dt * self.action_repeat

    @property
    def obs_dim(self) -> int:
        # 9 pose/vel (+ 3 smooth ref body vel) + n_thr actual + n_thr prev_action (+ 3 EKF bias)
        base = 9 + (3 if self.include_ref_vel_in_obs else 0) + 2 * self.thrusters.num_thrusters
        return base + (3 if self.include_bias_in_obs else 0)

    @property
    def act_dim(self) -> int:
        return self.thrusters.num_thrusters

    def to_dict(self) -> dict[str, Any]:
        return {
            "vessel": self.vessel.to_dict(),
            "thrusters": self.thrusters.to_dict(),
            "disturbance": self.disturbance.to_dict(),
            "ekf": self.ekf.to_dict(),
            "reference_model": self.reference_model.to_dict(),
            "reward": self.reward.to_dict(),
            "dt": self.dt,
            "action_repeat": self.action_repeat,
            "max_control_steps": self.max_control_steps,
            "include_ref_vel_in_obs": self.include_ref_vel_in_obs,
            "include_bias_in_obs": self.include_bias_in_obs,
            "max_dist_m": self.max_dist_m,
            "max_lin_vel_mps": self.max_lin_vel_mps,
            "max_yaw_vel_radps": self.max_yaw_vel_radps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvConfig":
        return cls(
            disturbance=DisturbanceConfig.from_dict(data.get("disturbance", {})),
            ekf=EKFConfig.from_dict(data.get("ekf", {})),
            reference_model=ReferenceModelConfig.from_dict(data.get("reference_model", {})),
            reward=RewardConfig.from_dict(data.get("reward", {})),
            dt=float(data.get("dt", 0.1)),
            action_repeat=int(data.get("action_repeat", 5)),
            max_control_steps=int(data.get("max_control_steps", 100)),
            include_ref_vel_in_obs=bool(data.get("include_ref_vel_in_obs", True)),
            include_bias_in_obs=bool(data.get("include_bias_in_obs", True)),
            max_dist_m=float(data.get("max_dist_m", 25.0)),
            max_lin_vel_mps=float(data.get("max_lin_vel_mps", 4.0)),
            max_yaw_vel_radps=float(data.get("max_yaw_vel_radps", 0.4)),
        )


DEFAULT_FOUR_CORNER_WAYPOINTS: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    (8.0, 0.0, 0.0),
    (8.0, 8.0, 0.0),
    (0.0, 8.0, 0.0),
    (0.0, 8.0, 30.0),
    (0.0, 0.0, 30.0),
)
