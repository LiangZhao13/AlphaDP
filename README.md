# AlphaDP

**AlphaDP** is a modular Python package for end-to-end Deep Reinforcement Learning (DRL) marine Dynamic Positioning (DP) control, benchmarked directly against classical **PID** and **MPC** baselines, with pluggable vessels (including the nonlinear **82.8 m Fossen MSS Toolbox OSV**), custom rewards, custom DRL algorithms, and custom neural network backbones.

## Key Features

- **Instant Pretrained Experience (`load_pretrained`)**: Five bundled pretrained DRL checkpoints (`PPO`, `TQC`, `DDPG`, `SAC`, `TD3`) let new users evaluate a converged DP ship immediately without training first, alongside a clean train-from-scratch workflow.
- **Classical DP Control Baselines (`alphadp/controllers/`)**: Includes a bounded weighted least-squares [`ThrustAllocator`](alphadp/controllers/allocation.py), Fossen MIMO pole-placement [`PIDDPController`](alphadp/controllers/pid.py) with EKF bias feedforward and anti-windup, and an offset-free condensed [`MPCDPController`](alphadp/controllers/mpc.py) with warm-started box-QP solving.
- **3-Level Custom Vessel & Thruster Architecture**:
  - **Level 1**: Modify hull dimensions, mass, hydrodynamic matrices, and windage areas via `VesselConfig`.
  - **Level 2**: Configure arbitrary thruster count, coordinates, limits, and fixed azimuth angles via `ThrusterConfig`.
  - **Level 3**: Replace the entire vessel dynamics by subclassing `BaseVessel` and implementing `acceleration(eta, nu, tau, current)`.
  - Includes the built-in nonlinear 82.8 m **MSS Toolbox OSV** (`MSSOSVVessel`, `mss_osv_env_config`) with Capytaine zero-frequency added mass, Coriolis coupling, ITTC-1957 quadratic surge drag, 20-strip Hoerner cross-flow drag, and 4 thrusters (2 bow tunnel + 2 stern azimuth at ±60°).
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

# Load the bundled converged PPO checkpoint (no training needed)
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

## Custom Vessels & MSS Toolbox OSV

```python
import alphadp

# Level 3: custom nonlinear vessel dynamics
class MyVessel(alphadp.BaseVessel):
    def acceleration(self, eta, nu, tau, current):
        ...

env = alphadp.make_env(vessel=MyVessel())

# Built-in 82.8 m nonlinear MSS Toolbox OSV with 4 thrusters (2 tunnel + 2 azimuth)
mss_vessel = alphadp.MSSOSVVessel()
mss_cfg = alphadp.mss_osv_env_config(disturbance="training_random", ekf=True)
res = alphadp.train(algo="PPO", env_config=mss_cfg, vessel=mss_vessel, save_dir="runs/mss_ppo")
```

## Example Notebooks

- `0_AlphaDP_Demo.ipynb` (`examples/0_AlphaDP_Demo.ipynb`): Reproducible **Path A** (instant pretrained PPO + GIF animation), **PID vs MPC vs PPO** comparison (four-corner & rough point-to-point), all 5 pretrained DRL models benchmark, and **Path B** (self-contained train-from-scratch PPO).
- `1_Custom_Reward_Design.ipynb` (`examples/1_Custom_Reward_Design.ipynb`): Designing custom rewards with `RewardBuilder`, adding custom Python terms, training, and evaluation.
- `2_Custom_DRL_Algorithm.ipynb` (`examples/2_Custom_DRL_Algorithm.ipynb`): Using Gymnasium (`AlphaDP-v0`, `make_vec_env`), improving built-in PPO, and writing a standalone custom A2C loop.
- `3_Custom_Neural_Network.ipynb` (`examples/3_Custom_Neural_Network.ipynb`): Plugging built-in backbones and registering a custom Multi-Head Feature-Group Attention + Gating backbone (`dp_attention`).
- `4_Custom_Vessel_MSS.ipynb` (`examples/4_Custom_Vessel_MSS.ipynb`): 3-level custom vessel customization (`VesselConfig`, `ThrusterConfig`, `BaseVessel`) and full training/evaluation comparison (`PPO` vs `PID` vs `MPC`) on the nonlinear **82.8 m MSS Toolbox OSV**.

## Running Tests

```bash
pytest -v
```
