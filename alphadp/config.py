"""Configuration dataclasses for AlphaDP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Tuple


@dataclass
class VesselConfig:
    """3-DOF Offshore Supply Vessel physical parameters (L = 76.2 m).

    M_bis and D_bis match the baseline `supply_dynamics` formulation verbatim.
    Projected wind areas (a_fw, a_lw, s_l) and beam/draft are estimated for a
    typical 76.2 m, 6000 t PSV/supply vessel with forward superstructure.
    """

    length: float = 76.2
    beam: float = 17.5
    draft: float = 6.0
    mass: float = 6000e3
    g: float = 9.81

    # Estimated projected wind areas for OSV superstructure
    a_fw: float = 220.0  # Frontal projected wind area [m^2]
    a_lw: float = 680.0  # Lateral projected wind area [m^2]
    s_l: float = 8.0     # Longitudinal centroid of lateral area forward of midship [m]

    # Non-dimensional Bis-system matrices (exact baseline parity)
    m_bis: Tuple[Tuple[float, float, float], ...] = (
        (1.1274, 0.0, 0.0),
        (0.0, 1.8902, -0.0744),
        (0.0, -0.0744, 0.1278),
    )
    d_bis: Tuple[Tuple[float, float, float], ...] = (
        (0.0358, 0.0, 0.0),
        (0.0, 0.1183, -0.0124),
        (0.0, -0.0041, 0.0308),
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VesselConfig":
        d = dict(data)
        if "m_bis" in d:
            d["m_bis"] = tuple(tuple(float(v) for v in row) for row in d["m_bis"])
        if "d_bis" in d:
            d["d_bis"] = tuple(tuple(float(v) for v in row) for row in d["d_bis"])
        return cls(**d)


@dataclass
class ThrusterConfig:
    """6-thruster configuration (4 tunnel thrusters + 2 main propellers)."""

    types: Tuple[str | float, ...] = ("T", "T", "T", "T", "M", "M")
    l_x: Tuple[float, ...] = (30.0, 22.0, -22.0, -30.0, -38.1, -38.1)
    l_y: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 8.0, -8.0)
    k_thr: Tuple[float, ...] = (3.2, 3.2, 3.2, 3.2, 31.2, 31.2)
    n_max: Tuple[float, ...] = (250.0, 250.0, 250.0, 250.0, 160.0, 160.0)
    t_n: float = 1.0  # First-order RPM lag time constant [s]

    @property
    def num_thrusters(self) -> int:
        return len(self.types)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThrusterConfig":
        d = dict(data)
        if "types" in d:
            parsed: list[str | float] = []
            for v in d["types"]:
                if isinstance(v, (int, float)):
                    parsed.append(float(v))
                elif isinstance(v, str) and v.strip().upper() in ("T", "M"):
                    parsed.append(v.strip().upper())
                else:
                    try:
                        parsed.append(float(v))
                    except (TypeError, ValueError):
                        parsed.append(str(v))
            d["types"] = tuple(parsed)
        for key in ("l_x", "l_y", "k_thr", "n_max"):
            if key in d:
                d[key] = tuple(float(v) for v in d[key])
        return cls(**d)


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
    """15-state Marine DP Extended Kalman Filter observer configuration."""

    enabled: bool = True
    wave_filtering: bool = True
    wave_omega0: float | None = None  # Auto-derived from 2*pi/wave_tp if None
    wave_lambda: float = 0.10
    bias_time_constant: float = 1000.0
    measurement_std: Tuple[float, float, float] = (0.01, 0.01, 0.0001)
    q_wave: Tuple[float, float, float] = (0.06, 0.06, 0.002)
    q_nu: Tuple[float, float, float] = (0.015, 0.015, 0.0015)
    q_bias: Tuple[float, float, float] = (0.18, 0.18, 0.18)
    bias_scale: Tuple[float, float, float] = (1e5, 1e5, 1e7)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EKFConfig":
        d = dict(data)
        for key in ("measurement_std", "q_wave", "q_nu", "q_bias", "bias_scale"):
            if key in d:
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
class EnvConfig:
    """Full AlphaDP environment configuration."""

    vessel: VesselConfig = field(default_factory=VesselConfig)
    thrusters: ThrusterConfig = field(default_factory=ThrusterConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig.training_random)
    ekf: EKFConfig = field(default_factory=EKFConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    dt: float = 0.1
    action_repeat: int = 5
    max_control_steps: int = 100
    include_bias_in_obs: bool = True

    # Safety termination bounds during training
    max_dist_m: float = 25.0
    max_lin_vel_mps: float = 4.0
    max_yaw_vel_radps: float = 0.4

    @property
    def control_dt(self) -> float:
        return self.dt * self.action_repeat

    @property
    def obs_dim(self) -> int:
        # 9 pose/vel + n_thr actual + n_thr prev_action (+ 3 EKF bias)
        base = 9 + 2 * self.thrusters.num_thrusters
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
            "reward": self.reward.to_dict(),
            "dt": self.dt,
            "action_repeat": self.action_repeat,
            "max_control_steps": self.max_control_steps,
            "include_bias_in_obs": self.include_bias_in_obs,
            "max_dist_m": self.max_dist_m,
            "max_lin_vel_mps": self.max_lin_vel_mps,
            "max_yaw_vel_radps": self.max_yaw_vel_radps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnvConfig":
        return cls(
            vessel=VesselConfig.from_dict(data.get("vessel", {})),
            thrusters=ThrusterConfig.from_dict(data.get("thrusters", {})),
            disturbance=DisturbanceConfig.from_dict(data.get("disturbance", {})),
            ekf=EKFConfig.from_dict(data.get("ekf", {})),
            reward=RewardConfig.from_dict(data.get("reward", {})),
            dt=float(data.get("dt", 0.1)),
            action_repeat=int(data.get("action_repeat", 5)),
            max_control_steps=int(data.get("max_control_steps", 100)),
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
