"""AlphaDP: End-to-End Deep Reinforcement Learning for Marine Dynamic Positioning."""

from alphadp.algorithms import (
    BaseBackbone,
    BaseDPAlgorithm,
    DDPGAgent,
    MLPBackbone,
    PPOAgent,
    PolicyAdapter,
    ReplayBuffer,
    ResidualMLPBackbone,
    SACAgent,
    SEAttentionBackbone,
    SelfAttentionBackbone,
    TD3Agent,
    TQCAgent,
    build_backbone,
    create_agent,
    list_algorithms,
    list_backbones,
    load_checkpoint,
    load_model,
    register_algorithm,
    register_backbone,
    wrap_policy,
)
from alphadp.config import (
    DEFAULT_FOUR_CORNER_WAYPOINTS,
    DisturbanceConfig,
    EKFConfig,
    EnvConfig,
    RewardConfig,
    ThrusterConfig,
    VesselConfig,
)
from alphadp.controllers import (
    BaseDPController,
    MPCDPController,
    PIDDPController,
    ThrustAllocator,
)
from alphadp.envs import (
    GYM_ENV_ID,
    GymVecSupplyVesselDPEnv,
    RewardBuilder,
    RewardContext,
    SupplyVesselDPEnv,
    VecSupplyVesselDPEnv,
    list_reward_terms,
    make_env,
    make_vec_env,
    register_gym_envs,
)
from alphadp.evaluation import (
    EvalResult,
    animate_trajectory,
    evaluate,
    plot_controller_comparison,
    plot_disturbances,
    plot_ekf_diagnostics,
    plot_eval_report,
    plot_tracking_and_thrusters,
    plot_training_curves,
    plot_trajectory,
)
from alphadp.physics import (
    BaseVessel,
    DPSimulator,
    EnvironmentalDisturbanceModel,
    MSSOSVVessel,
    MarineDPEKF,
    SupplyVesselModel,
    ThrusterSystem,
    mss_osv_env_config,
    mss_osv_thruster_config,
)
from alphadp.pretrained_zoo import get_pretrained_info, list_pretrained, load_pretrained
from alphadp.training import TrainResult, train

# Auto-register "AlphaDP-v0" so `gymnasium.make("AlphaDP-v0")` works out of the box
register_gym_envs()

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "GYM_ENV_ID",
    # Pretrained instant-experience zoo
    "load_pretrained",
    "list_pretrained",
    "get_pretrained_info",
    # High-level workflow API
    "train",
    "evaluate",
    "list_algorithms",
    "register_algorithm",
    "create_agent",
    "wrap_policy",
    "load_model",
    "load_checkpoint",
    "TrainResult",
    "EvalResult",
    # Classical DP controllers
    "BaseDPController",
    "ThrustAllocator",
    "PIDDPController",
    "MPCDPController",
    # Custom neural network backbone interface
    "BaseBackbone",
    "MLPBackbone",
    "ResidualMLPBackbone",
    "SEAttentionBackbone",
    "SelfAttentionBackbone",
    "list_backbones",
    "register_backbone",
    "build_backbone",
    # Base & built-in algorithm classes
    "BaseDPAlgorithm",
    "PolicyAdapter",
    "ReplayBuffer",
    "PPOAgent",
    "DDPGAgent",
    "TD3Agent",
    "SACAgent",
    "TQCAgent",
    # Gymnasium factories
    "make_env",
    "make_vec_env",
    "GymVecSupplyVesselDPEnv",
    "register_gym_envs",
    # Custom reward interface
    "RewardBuilder",
    "RewardContext",
    "list_reward_terms",
    # Configurations
    "EnvConfig",
    "VesselConfig",
    "ThrusterConfig",
    "DisturbanceConfig",
    "EKFConfig",
    "RewardConfig",
    "DEFAULT_FOUR_CORNER_WAYPOINTS",
    # Vessels, Environments & Physics
    "BaseVessel",
    "SupplyVesselModel",
    "MSSOSVVessel",
    "mss_osv_thruster_config",
    "mss_osv_env_config",
    "ThrusterSystem",
    "EnvironmentalDisturbanceModel",
    "MarineDPEKF",
    "DPSimulator",
    "SupplyVesselDPEnv",
    "VecSupplyVesselDPEnv",
    # Plotting & Animation
    "plot_training_curves",
    "plot_trajectory",
    "plot_tracking_and_thrusters",
    "plot_ekf_diagnostics",
    "plot_disturbances",
    "plot_eval_report",
    "animate_trajectory",
    "plot_controller_comparison",
]
