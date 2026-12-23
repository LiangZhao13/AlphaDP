# AlphaDP

**AlphaDP** is a modular Python package for end-to-end Deep Reinforcement Learning (DRL) marine Dynamic Positioning (DP) control built around the nonlinear **82.8 m Fossen MSS Toolbox Offshore Supply Vessel** (`MSSOSVVessel`, 4 thrusters: 2 bow tunnel + 2 stern azimuth at ±60°) and a physics-based 3rd-order [`DPReferenceModel`](alphadp/physics/reference_model.py) (`obs_dim=23`, `act_dim=4`), benchmarked directly against classical **PID** and **MPC** baselines, with custom vessels, custom rewards, custom DRL algorithms, and custom neural network backbones.

## Key Features

- **Nonlinear 82.8 m MSS Toolbox OSV Built-In (`MSSOSVVessel`)**:
  - Sole built-in default vessel across the simulator, environments, EKF observer, controllers, and pretrained zoo.
  - Parameters from Thor I. Fossen's MSS Toolbox (`osv.m` / `supply.mat`): `Lpp = 82.8 m`, `B = 19.2 m`, `T = 6.0 m`, `m = 6,362,208.5 kg`, `x_g = -5.386 m`.
  - Rigid-body + Capytaine zero-frequency added mass `A(ω=0)` shifted from CG to midships CO, nonlinear Coriolis-centripetal coupling `C_RB(ν)ν + C_A(ν_r)ν_r`, ITTC-1957 quadratic surge drag (`XuuITTC`), and 20-strip Hoerner cross-flow drag (`crossFlowDrag`, `Cd_2D = 0.80`).
  - **4-thruster layout**: 2 bow tunnel thrusters (`400 kN @ ±140 RPM`, `l_x = 37, 35 m`) + 2 stern azimuth thrusters fixed at `±60°` (`420 kN @ ±150 RPM`, `655 kN @ ±200 RPM`, `(-41.4, ±7.0) m`).
- **Physics-Based 3rd-Order Reference Model ([`DPReferenceModel`](alphadp/physics/reference_model.py) / [`ReferenceModelConfig`](alphadp/config.py))**:
  - Replaces raw step setpoints with critically damped, zero-overshoot smooth position/heading trajectories `(η_d, ν_d, ν̇_d)` derived directly from `MSSOSVVessel` inertia/damping and 4-thruster capability (`wn = (0.199, 0.201) rad/s`, `v_max = (0.80 m/s, 4.0°/s)`, `a_max = (0.0474 m/s², 0.465°/s²)`).
  - Used **uniformly across all controllers**: DRL receives normalized desired velocity `ν_d` inside the 23-dim observation (`[9:12]`) and tracks velocity error `ν - ν_d`, while PID and MPC track `(η_d, ν_d)` with body-frame feedforward `τ_ff = M ν̇_d + D ν_d`.
- **Instant Pretrained Experience (`load_pretrained`)**: Five bundled converged pretrained DRL checkpoints (`PPO`, `TQC`, `DDPG`, `SAC`, `TD3`) trained directly on `MSSOSVVessel` + `DPReferenceModel` let you evaluate a nonlinear DP ship immediately without training first, alongside a clean train-from-scratch workflow.
- **Classical DP Control Baselines (`alphadp/controllers/`)**: Includes a bounded weighted least-squares [`ThrustAllocator`](alphadp/controllers/allocation.py), Fossen MIMO pole-placement [`PIDDPController`](alphadp/controllers/pid.py) (`wn=(0.26, 0.26, 0.26)`) with EKF bias feedforward and anti-windup, and an offset-free condensed [`MPCDPController`](alphadp/controllers/mpc.py) with warm-started box-QP solving.
- **3-Level Custom Vessel & Thruster Architecture**:
  - **Level 1**: Modify hull dimensions, mass, hydrodynamic damping, and windage areas via `VesselConfig`.
  - **Level 2**: Configure arbitrary thruster count, coordinates, limits, and fixed azimuth angles via `ThrusterConfig`.
  - **Level 3**: Replace the entire vessel dynamics by subclassing `BaseVessel` and implementing `acceleration(eta, nu, tau, current)`.
- **Environmental Disturbances & EKF Observer**: Realistic Wind (Blendermann-style aerodynamics + Gauss-Markov gusts), Waves (1st-order WF motion + 2nd-order drift), Ocean Current, and a 15-state Joseph-form EKF wave-filtering observer.
- **Unified Multi-Algorithm DRL Suite**: One-line switching between `PPO`, `TD3`, `SAC`, `DDPG`, and `TQC`, plus real-time checkpoint and log saving.
- **Custom Reward, DRL Algorithm & Neural Network Interfaces**: `RewardBuilder` / `reward_fn(ctx)`, Gymnasium `AlphaDP-v0` / `make_vec_env` / `@register_algorithm`, and `@register_backbone` (`mlp`, `residual`, `se_mlp`, `attention`).
- **Publication-Quality Evaluation, Comparison & Animation**: `alphadp.evaluate(..., animate=True)` logs full `0.1 s` signals (`signals.csv`, `segment_summary.csv`, `summary.json`, `report.txt`), generates large pure-black Arial + LaTeX diagnostic plots (supporting arbitrary thruster layouts), saves trajectory GIF animations, and compares multiple controllers via `plot_controller_comparison(...)`.

## Installation

```bash
pip install -e .
```

## Quick Start

### Path A — Instant Demo (Pretrained Model + PID/MPC Comparison)

```python
import alphadp

# Load the bundled converged PPO checkpoint (trained on MSSOSVVessel, no training needed)
ppo = alphadp.load_pretrained("PPO")
res_ppo = alphadp.evaluate(
    ppo,
    mode="four_corner",
    disturbance="moderate",
    animate=True,
    save_dir="runs/demo_ppo",
)

# Compare against classical PID and MPC under the exact same sea state
pid = alphadp.PIDDPController()
mpc = alphadp.MPCDPController()
res_pid = alphadp.evaluate(pid, mode="four_corner", disturbance="moderate", save_dir="runs/demo_pid")
res_mpc = alphadp.evaluate(mpc, mode="four_corner", disturbance="moderate", save_dir="runs/demo_mpc")

alphadp.plot_controller_comparison(
    {"PPO (Pretrained)": res_ppo, "PID": res_pid, "MPC": res_mpc},
    save_dir="runs/comparison",
)
```

### Path B — Train From Scratch

```python
import alphadp

result = alphadp.train(algo="PPO", total_steps=245_760, save_dir="runs/ppo_scratch")
alphadp.evaluate(result.best_model_path, mode="four_corner", disturbance="moderate")
```

## Benchmark Summary (82.8 m Nonlinear MSS OSV + `DPReferenceModel`)

Results from `examples/0_AlphaDP_Demo.ipynb` (`moderate` four-corner test, seed `42`, EKF wave filtering enabled, physics-based 3rd-order `DPReferenceModel` enabled uniformly for all controllers):

| Controller | Trained Steps | FC Eval Reward | Mean Pos Err (m) | Max End Pos Err (m) | Mean Yaw Err (deg) | Thr Util (%) |
|---|---:|---:|---:|---:|---:|---:|
| MPC (Offset-Free QP) | — | **+78.8** | **0.266** | **0.251** | **0.57** | 54.2 |
| PID (Pole-Placement) | — | +70.5 | 0.291 | 0.540 | 0.76 | 47.8 |
| **DDPG (Pretrained)** | 260,000 | +31.7 | 0.411 | 0.311 | 1.00 | 41.3 |
| **PPO (Pretrained)** | 491,520 | +12.3 | 0.433 | 0.359 | 0.84 | 66.5 |
| **TD3 (Pretrained)** | 400,000 | +6.4 | 0.472 | 0.253 | 1.16 | 40.7 |
| **TQC (Pretrained)** | 200,000 | -45.3 | 0.622 | 0.464 | 0.91 | 48.1 |
| **SAC (Pretrained)** | 460,000 | -59.1 | 0.690 | 0.385 | 1.30 | 46.7 |

On the **rough** point-to-point stress test (`[0, 0, 0°] → [10, 6, 30°]`, `80 s`):
- **PPO (Pretrained)**: final error `0.223 m` / `0.724°`, settling time `75.8 s`.
- **PID (Pole-Placement)**: final error `0.782 m` / `1.99°`, did not settle within `0.5 m / 2°`.
- **MPC (Offset-Free QP)**: final error `0.801 m` / `2.23°`, did not settle within `0.5 m / 2°`.

## Custom Vessels

`MSSOSVVessel` is used automatically by default (`EnvConfig()`, `make_env()`, `DPSimulator()`). To customize vessel physics or thruster geometry:

```python
import alphadp

# Level 1 & 2: tweak hull or thruster parameters
env_cfg = alphadp.EnvConfig(
    vessel=alphadp.VesselConfig(length=90.0, mass=7_200_000.0, cd_2d=0.85),
    thrusters=alphadp.ThrusterConfig(n_max=(150.0, 150.0, 160.0, 210.0)),
)
env = alphadp.make_env(env_config=env_cfg)

# Level 3: custom nonlinear vessel dynamics
class MyVessel(alphadp.BaseVessel):
    def acceleration(self, eta, nu, tau, current):
        ...

env_custom = alphadp.make_env(vessel=MyVessel())
```

## Example Notebooks

All four notebooks are executed end-to-end with saved outputs and plots on the default nonlinear **82.8 m MSS Toolbox OSV** with the physics-based 3rd-order `DPReferenceModel`:

- `0_AlphaDP_Demo.ipynb` (`examples/0_AlphaDP_Demo.ipynb`): Reproducible **Path A** (instant pretrained PPO + GIF animation), **PID vs MPC vs PPO** comparison (moderate four-corner & rough point-to-point), all 5 converged pretrained DRL models benchmark, and **Path B** (self-contained train-from-scratch PPO, `368,640` steps: `EvalRew=-52.74`, `MeanPos=0.538 m`, `MaxEndPos=0.388 m`).
- `1_Custom_Reward_Design.ipynb` (`examples/1_Custom_Reward_Design.ipynb`): Designing custom rewards with `RewardBuilder`, adding custom Python terms, training (`EvalRew=+53.34`, `MeanPos=0.450 m`, `MaxEndPos=0.357 m`), and evaluation (moderate P2P settling `31.8 s`).
- `2_Custom_DRL_Algorithm.ipynb` (`examples/2_Custom_DRL_Algorithm.ipynb`): Using Gymnasium (`AlphaDP-v0`, `make_vec_env`), improving built-in PPO (`RESIDUAL_PPO`: `EvalRew=-86.44`, `MeanPos=0.638 m`, `MaxEndPos=0.625 m`), and writing a standalone custom A2C loop.
- `3_Custom_Neural_Network.ipynb` (`examples/3_Custom_Neural_Network.ipynb`): Plugging built-in backbones and registering a custom 23-dim (7 physical token groups) Multi-Head Feature-Group Attention + Gating backbone (`dp_attention`: `EvalRew=-98.62`, `MeanPos=0.813 m`, `MaxEndPos=0.395 m`).

## Running Tests

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v
```
