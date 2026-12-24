# AlphaDP

**AlphaDP** is a modular Python package for end-to-end Deep Reinforcement Learning (DRL) marine Dynamic Positioning (DP) control built around the nonlinear **82.8 m Fossen MSS Toolbox Offshore Supply Vessel** (`MSSOSVVessel`, 4 thrusters: 2 bow tunnel + 2 stern azimuth at ±60°) and a model-free 3rd-order [`DPReferenceModel`](alphadp/physics/reference_model.py) (`obs_dim=23`, `act_dim=4`), benchmarked directly against classical **PID** and **MPC** baselines, with custom rewards, custom DRL algorithms, and custom neural network backbones.

## Key Features

- **Fixed Nonlinear 82.8 m MSS Toolbox OSV Plant (`MSSOSVVessel`)**:
  - Single fixed vessel plant model used inside the simulator and classical model-based baselines, while the reference model, kinematic EKF observer, and DRL agents remain hydrodynamically model-free.
  - Parameters from Thor I. Fossen's MSS Toolbox (`osv.m` / `supply.mat`): `Lpp = 82.8 m`, `B = 19.2 m`, `T = 6.0 m`, `m = 6,362,208.5 kg`, `x_g = -5.386 m`.
  - Rigid-body + Capytaine zero-frequency added mass `A(ω=0)` shifted from CG to midships CO, nonlinear Coriolis-centripetal coupling `C_RB(ν)ν + C_A(ν_r)ν_r`, ITTC-1957 quadratic surge drag (`XuuITTC`), and 20-strip Hoerner cross-flow drag (`crossFlowDrag`, `Cd_2D = 0.80`).
  - **4-thruster layout**: 2 bow tunnel thrusters (`400 kN @ ±140 RPM`, `l_x = 37, 35 m`) + 2 stern azimuth thrusters fixed at `±60°` (`420 kN @ ±150 RPM`, `655 kN @ ±200 RPM`, `(-41.4, ±7.0) m`).
- **Model-Free 3rd-Order Reference Model ([`DPReferenceModel`](alphadp/physics/reference_model.py) / [`ReferenceModelConfig`](alphadp/config.py))**:
  - Replaces raw step setpoints with critically damped, zero-overshoot smooth position/heading trajectories `(η_d, ν_d, ν̇_d)` parameterized purely by configurable engineering limits (`wn = (0.199, 0.201) rad/s`, `v_max = (0.80 m/s, 4.0°/s)`, `a_max = (0.0474 m/s², 0.465°/s²)`) with zero dependence on vessel hydrodynamic matrices (`M`, `D`) or thruster allocation geometry.
  - Used **uniformly across all controllers in the vessel's current body frame**: desired velocity is projected via `ν_d^b = R(ψ)^T η̇_d` (with rotational derivative `ν̇_d^b = R(ψ)^T η̈_d - S(r) ν_d^b` and velocity-saturation-consistent acceleration). DRL receives `ν_d^b` in the 23-dim observation (`[9:12]`) and tracks `ν - ν_d^b`; PID and MPC track `(η_d, ν_d^b)` with feedforward `τ_ff = M ν̇_d^b + D ν_d^b`.
- **Instant Pretrained Experience (`load_pretrained`)**: Five bundled converged pretrained DRL checkpoints (`PPO`, `TQC`, `DDPG`, `SAC`, `TD3`) trained directly on `MSSOSVVessel` + `DPReferenceModel` let you evaluate a nonlinear DP ship immediately without training first, alongside a clean train-from-scratch workflow.
- **Classical DP Control Baselines (`alphadp/controllers/`)**: Includes a bounded weighted least-squares [`ThrustAllocator`](alphadp/controllers/allocation.py), Fossen MIMO pole-placement [`PIDDPController`](alphadp/controllers/pid.py) (`wn=(0.26, 0.26, 0.26)`) with EKF bias feedforward and anti-windup, and an offset-free diagonally preconditioned [`MPCDPController`](alphadp/controllers/mpc.py) with warm-started box-QP solving and solver telemetry.
- **Environmental Disturbances & Model-Free Kinematic EKF Observer**: Realistic Wind (Blendermann-style aerodynamics + Gauss-Markov gusts), Waves (1st-order WF motion + 2nd-order drift), Ocean Current (with exact nonlinear equivalent load `τ_{c,eq} = M(f(ν_c) - f(0))`), and a 15-state Joseph-form kinematic Singer-acceleration EKF wave-filtering observer requiring zero vessel hydrodynamic matrices (`M`, `D`) or thruster force inputs.
- **Unified Multi-Algorithm DRL Suite**: One-line switching between `PPO`, `TD3`, `SAC`, `DDPG`, and `TQC`, plus real-time checkpoint and log saving.
- **Custom Reward, DRL Algorithm & Neural Network Interfaces**: `RewardBuilder` / `reward_fn(ctx)`, Gymnasium `AlphaDP-v0` / `make_vec_env` / `@register_algorithm`, and `@register_backbone` (`mlp`, `residual`, `se_mlp`, `attention`).
- **Publication-Quality Evaluation, Comparison & Animation**: `alphadp.evaluate(..., animate=True)` logs full `0.1 s` signals (`signals.csv`, `segment_summary.csv`, `summary.json`, `report.txt`), generates large pure-black Arial + LaTeX diagnostic plots, saves trajectory GIF animations, and compares multiple controllers via `plot_controller_comparison(...)`.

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

Results from `examples/0_AlphaDP_Demo.ipynb` (`moderate` four-corner test, seed `42`, model-free kinematic EKF wave filtering enabled, model-free 3rd-order `DPReferenceModel` enabled uniformly for all controllers).

> **Note:** Mean tracking errors are computed relative to the filtered reference trajectory (`η_d`), whereas endpoint errors and settling times are measured against the original operator setpoints (`η_sp`).

| Controller | Trained Steps | FC Eval Reward | Mean Tracking Error (m) | Max End Setpoint Error (m) | Mean Heading Tracking Error (deg) | Thr Util (%) |
|---|---:|---:|---:|---:|---:|---:|
| PID (Pole-Placement) | — | **-12.7** | **0.370** | 0.475 | 1.18 | 54.3 |
| **PPO (Pretrained)** | 737,280 | -54.5 | 0.594 | **0.392** | **1.06** | 59.3 |
| MPC (Offset-Free QP) | — | -104.9 | 0.558 | 0.657 | 1.50 | 64.2 |
| **DDPG (Pretrained)** | 400,000 | -106.0 | 0.614 | 0.675 | 1.21 | 50.4 |
| **TD3 (Pretrained)** | 385,000 | -108.0 | 0.585 | 0.582 | 1.88 | 46.9 |
| **SAC (Pretrained)** | 560,000 | -108.6 | 0.603 | 0.695 | 1.67 | 45.0 |
| **TQC (Pretrained)** | 439,896 | -111.5 | 0.650 | 0.676 | 1.39 | 49.6 |

On the **rough** point-to-point stress test (`[0, 0, 0°] → [10, 6, 30°]`, `120 s`, settling requires holding within `0.5 m / 2°` continuously for `≥ 10 s`):
- **MPC (Offset-Free QP)**: final setpoint error `0.173 m` / `1.580°`, `insufficient_hold_time` (`hold=4.0 s`, solver `0/240` failures).
- **PPO (Pretrained)**: final setpoint error `0.483 m` / `0.753°`, `insufficient_hold_time` (`hold=1.4 s`).
- **PID (Pole-Placement)**: final setpoint error `0.815 m` / `0.505°`, `not_settled`.

## Example Notebooks

All four notebooks are executed end-to-end with saved outputs and plots on the default nonlinear **82.8 m MSS Toolbox OSV** with the model-free 3rd-order `DPReferenceModel` and model-free kinematic `MarineDPEKF`:

- `0_AlphaDP_Demo.ipynb` (`examples/0_AlphaDP_Demo.ipynb`): Reproducible **Path A** (instant pretrained PPO + GIF animation), **PID vs MPC vs PPO** comparison (moderate four-corner & `120 s` rough point-to-point with `>= 10 s` hold criterion), all 5 converged pretrained DRL models benchmark, and **Path B** (self-contained train-from-scratch PPO, `368,640` steps: `EvalRew=-136.39`, `MeanTrack=0.771 m`, `MaxEndSetpt=0.860 m`).
- `1_Custom_Reward_Design.ipynb` (`examples/1_Custom_Reward_Design.ipynb`): Designing custom rewards with `RewardBuilder`, adding custom Python terms, training (`EvalRew=-76.52`, `MeanPos=0.594 m`, `MaxEndPos=0.671 m`), and evaluation (moderate P2P final error `0.328 m / 0.223°`, `insufficient_hold_time`, `hold=1.1 s`).
- `2_Custom_DRL_Algorithm.ipynb` (`examples/2_Custom_DRL_Algorithm.ipynb`): Using Gymnasium (`AlphaDP-v0`, `make_vec_env`), improving built-in PPO (`RESIDUAL_PPO`: `EvalRew=-167.75`, `MeanPos=0.886 m`, `MaxEndPos=1.047 m`), and writing a standalone custom A2C loop.
- `3_Custom_Neural_Network.ipynb` (`examples/3_Custom_Neural_Network.ipynb`): Plugging built-in backbones and registering a custom 23-dim (7 physical token groups) Multi-Head Feature-Group Attention + Gating backbone (`dp_attention`: `EvalRew=-142.13`, `MeanPos=0.696 m`, `MaxEndPos=0.596 m`).

## Running Tests

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -v
```
