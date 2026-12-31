# AlphaDP

**AlphaDP** is a modular Python package for end-to-end Deep Reinforcement Learning (DRL) marine Dynamic Positioning (DP) control, built around the nonlinear **82.8 m Fossen MSS Toolbox Offshore Supply Vessel** (`MSSOSVVessel`) and benchmarked directly against classical **PID** and **MPC** baselines.

Its decoupled architecture separates the physical vessel simulator from the control stack: the **3rd-order reference model**, the **15-state kinematic EKF observer**, and all **DRL agents** are **hydrodynamically model-free**—requiring zero knowledge of vessel inertia (`M`), damping (`D`), or thruster layout matrices.

---

## Key Capabilities

- **Fixed Nonlinear 82.8 m MSS OSV Plant (`MSSOSVVessel`)**: Authentic 3-DOF dynamics from Thor I. Fossen's MSS Toolbox (`osv.m` / `supply.mat`) with Capytaine zero-frequency added mass, nonlinear Coriolis-centripetal coupling, ITTC-1957 quadratic surge drag, 20-strip Hoerner cross-flow drag, and a 4-thruster layout (2 bow tunnel + 2 stern azimuth fixed at $\pm 60^\circ$).
- **Model-Free 3rd-Order Reference Model (`DPReferenceModel`)**: Generates critically damped, zero-overshoot smooth trajectories $(\eta_d, \nu_d, \dot{\nu}_d)$ parameterized solely by configurable engineering limits (`wn_xy`, `wn_psi`, `v_max`, `a_max`), projected uniformly into the vessel's current body frame.
- **Model-Free 15-State Kinematic EKF (`MarineDPEKF`)**: Combines a 2nd-order linear wave filter with a rigid-body Singer-acceleration kinematic model ($x = [\xi_w, \eta_w, \eta, \nu, a_{\text{ned}}]^T$), analytical Jacobian, wrapped yaw innovation `ssa()`, and Joseph-form covariance update.
- **Instant Pretrained Model Zoo**: Five bundled converged DRL checkpoints (`PPO`, `DDPG`, `TD3`, `SAC`, `TQC`) ready for immediate evaluation via `alphadp.load_pretrained(...)`.
- **Classical DP Baselines**: Bounded weighted least-squares `ThrustAllocator`, Fossen MIMO pole-placement `PIDDPController`, and offset-free diagonally preconditioned box-QP `MPCDPController`.
- **Extensible Research Interfaces**: Custom rewards (`RewardBuilder` / `RewardContext`), custom DRL algorithms (Gymnasium `AlphaDP-v0`, `make_vec_env`, `@register_algorithm`), and custom neural network backbones (`mlp`, `residual`, `se_mlp`, `attention`, `@register_backbone`).
- **Publication-Quality Evaluation**: Full `0.1 s` signal logging (`signals.csv`, `segment_summary.csv`, `summary.json`, `report.txt`), diagnostic plots, trajectory GIF animations, and multi-controller comparison charts.

---

## Architecture Overview

```text
Operator Setpoint (eta_sp)
        │
        ▼
┌────────────────────────────┐
│   DPReferenceModel (3rd)   │  Model-free (wn, v_max, a_max)
│   eta_d, nu_d^b, nu_d_dot  │
└─────────────┬──────────────┘
              │
              ▼
┌────────────────────────────┐        ┌──────────────────────────┐
│  Controller (DRL/PID/MPC)  │───────►│     ThrusterSystem       │
│  obs_dim=23, act_dim=4     │  a_cmd │  4 thrusters, 1st-order  │
└─────────────▲──────────────┘        │  RPM lag (T_n = 1.0 s)   │
              │                       └────────────┬─────────────┘
              │ eta_hat, nu_hat,                   │ tau_thr
              │ a_body_hat                         ▼
┌─────────────┴──────────────┐        ┌──────────────────────────┐
│   MarineDPEKF (15-state)   │◄───────│   MSSOSVVessel + Env     │
│   Model-free kinematic WF  │ eta_m  │  Wind / Wave / Current   │
└────────────────────────────┘        └──────────────────────────┘
```

---

## Benchmark Highlights

Evaluated on the `moderate` four-corner maneuver (seed `42`) with the model-free kinematic EKF and 3rd-order `DPReferenceModel` enabled uniformly across all controllers:

| Controller | Trained Steps | Eval Reward | Mean Tracking Error (m) | Max End Setpoint Error (m) | Mean Heading Error (deg) | Thr Util (%) |
|---|---:|---:|---:|---:|---:|---:|
| PID (Pole-Placement) | — | **-12.7** | **0.370** | 0.475 | 1.18 | 54.3 |
| **PPO (Pretrained)** | 737,280 | -54.5 | 0.594 | **0.392** | **1.06** | 59.3 |
| MPC (Offset-Free QP) | — | -104.9 | 0.558 | 0.657 | 1.50 | 64.2 |
| **DDPG (Pretrained)** | 400,000 | -106.0 | 0.614 | 0.675 | 1.21 | 50.4 |
| **TD3 (Pretrained)** | 385,000 | -108.0 | 0.585 | 0.582 | 1.88 | 46.9 |
| **SAC (Pretrained)** | 560,000 | -108.6 | 0.603 | 0.695 | 1.67 | 45.0 |
| **TQC (Pretrained)** | 439,896 | -111.5 | 0.650 | 0.676 | 1.39 | 49.6 |

See [Evaluation & Benchmarks](guides/evaluation-and-benchmarks.md) for the `rough` point-to-point stress test and details on all four example notebooks.

---

## Next Steps

- [Installation](getting-started/installation.md) — set up AlphaDP, tests, and local docs preview.
- [Quick Start](getting-started/quickstart.md) — evaluate pretrained models or train from scratch in minutes.
- [Vessel & Disturbances](physics/vessel-and-environment.md) — explore the nonlinear 82.8 m OSV equations.
- [Reference Model & Kinematic EKF](physics/reference-model-and-ekf.md) — mathematical formulation of the decoupled guidance and observer stack.
- [API Reference](api/reference.md) — browse all public classes, functions, and configuration dataclasses.
