# API Reference

All public symbols listed below are exported directly from the top-level `alphadp` package (`alphadp/__init__.py`).

---

## Pretrained Model Zoo

| Symbol | Module | Description |
|---|---|---|
| `list_pretrained()` | `alphadp.pretrained_zoo` | Return names of bundled pretrained checkpoints (`PPO`, `TQC`, `DDPG`, `SAC`, `TD3`) |
| `get_pretrained_info(algo=None)` | `alphadp.pretrained_zoo` | Return `manifest.json` metadata for one or all pretrained models |
| `load_pretrained(algo="PPO", device=None, return_metadata=False)` | `alphadp.pretrained_zoo` | Load a bundled converged DRL agent in evaluation mode |

---

## High-Level Training & Evaluation

| Symbol | Module | Description |
|---|---|---|
| `train(...)` | `alphadp.training` | Unified on-policy / off-policy training loop returning `TrainResult` |
| `TrainResult` | `alphadp.training` | Dataclass containing checkpoint paths, metrics, histories, and elapsed time |
| `evaluate(...)` | `alphadp.evaluation` | Evaluate any DRL agent, classical controller, or policy returning `EvalResult` |
| `EvalResult` | `alphadp.evaluation` | Dataclass containing `signals`, `segment_summary`, `metrics`, and saved file paths |

---

## Configuration Dataclasses

| Symbol | Module | Description |
|---|---|---|
| `EnvConfig` | `alphadp.config` | Full environment configuration (`obs_dim=23`, `act_dim=4`, `dt=0.1`, `action_repeat=5`) |
| `DisturbanceConfig` | `alphadp.config` | Wind, 1st/2nd-order wave, and current config with `calm()`, `moderate()`, `rough()`, `training_random()` presets |
| `EKFConfig` | `alphadp.config` | 15-state model-free kinematic EKF parameters (`wave_filtering`, `accel_time_constant`, noise covariances) |
| `ReferenceModelConfig` | `alphadp.config` | Model-free 3rd-order reference model limits (`wn_xy`, `wn_psi`, `v_max_*`, `a_max_*`) |
| `RewardConfig` | `alphadp.config` | Default dense DP reward weights |
| `DEFAULT_FOUR_CORNER_WAYPOINTS` | `alphadp.config` | Default 6-waypoint four-corner benchmark maneuver |

---

## Physics, Observer & Environments

| Symbol | Module | Description |
|---|---|---|
| `MSSOSVVessel` | `alphadp.physics` | Fixed nonlinear 3-DOF 82.8 m Fossen MSS Toolbox OSV plant |
| `ThrusterSystem` | `alphadp.physics` | Fixed 4-thruster propulsion system with first-order RPM lag |
| `EnvironmentalDisturbanceModel` | `alphadp.physics` | Batched wind, 1st/2nd-order wave, and Gauss-Markov ocean current generator |
| `DPReferenceModel` | `alphadp.physics` | Model-free 3rd-order critically damped trajectory filter with body-frame projection |
| `MarineDPEKF` | `alphadp.physics` | Model-free 15-state Joseph-form kinematic Singer-acceleration EKF |
| `DPSimulator` | `alphadp.physics` | Unified batched simulator combining vessel, thrusters, disturbances, sensor, and EKF |
| `DPEnv` / `VecDPEnv` | `alphadp.envs` | Single and vectorized DP simulation environments |
| `GYM_ENV_ID` | `alphadp.envs` | Registered Gymnasium environment ID (`"AlphaDP-v0"`) |
| `make_env` / `make_vec_env` / `GymVecDPEnv` / `register_gym_envs` | `alphadp.envs` | Gymnasium factory and registration utilities |

---

## Classical Controllers

| Symbol | Module | Description |
|---|---|---|
| `BaseDPController` | `alphadp.controllers` | Abstract base class for classical DP controllers |
| `ThrustAllocator` | `alphadp.controllers` | Bounded weighted least-squares 3-DOF wrench-to-RPM allocator |
| `PIDDPController` | `alphadp.controllers` | Fossen MIMO pole-placement PID controller with anti-windup and reference feedforward |
| `MPCDPController` | `alphadp.controllers` | Offset-free diagonally preconditioned box-QP MPC with warm-start and solver telemetry |

---

## Algorithms, Backbones & Custom Rewards

| Symbol | Module | Description |
|---|---|---|
| `BaseDPAlgorithm` | `alphadp.algorithms` | Base interface for built-in and custom DRL agents |
| `PPOAgent`, `DDPGAgent`, `TD3Agent`, `SACAgent`, `TQCAgent` | `alphadp.algorithms` | Built-in continuous-control DRL implementations |
| `ReplayBuffer` | `alphadp.algorithms` | Off-policy replay buffer |
| `list_algorithms`, `register_algorithm`, `create_agent` | `alphadp.algorithms` | Algorithm registry and factory |
| `PolicyAdapter`, `wrap_policy` | `alphadp.algorithms` | Adapter for evaluating arbitrary callable policies |
| `load_model`, `load_checkpoint` | `alphadp.algorithms` | Safe checkpoint loader returning agent (and metadata) |
| `BaseBackbone`, `MLPBackbone`, `ResidualMLPBackbone`, `SEAttentionBackbone`, `SelfAttentionBackbone` | `alphadp.algorithms` | Built-in pluggable feature-extractor backbones |
| `list_backbones`, `register_backbone`, `build_backbone` | `alphadp.algorithms` | Backbone registry and factory |
| `RewardBuilder`, `RewardContext`, `list_reward_terms` | `alphadp.envs` | Composable custom reward builder and signal container |

---

## Plotting & Animation

| Symbol | Module | Description |
|---|---|---|
| `plot_training_curves` | `alphadp.evaluation` | Plot training and periodic evaluation reward curves |
| `plot_trajectory` | `alphadp.evaluation` | Plot NED vessel trajectory, heading arrows, and waypoints |
| `plot_tracking_and_thrusters` | `alphadp.evaluation` | Plot pose/velocity tracking errors and thruster RPM/force histories |
| `plot_ekf_diagnostics` | `alphadp.evaluation` | Plot EKF wave filtering, velocity, and acceleration estimation accuracy |
| `plot_disturbances` | `alphadp.evaluation` | Plot wind, 2nd-order wave drift, and nonlinear equivalent current loads |
| `plot_eval_report` | `alphadp.evaluation` | Generate full suite of evaluation diagnostic figures |
| `animate_trajectory` | `alphadp.evaluation` | Render trajectory GIF animation |
| `plot_controller_comparison` | `alphadp.evaluation` | Side-by-side multi-controller comparison figures and summary metrics |
