# Evaluation & Benchmarks

`alphadp.evaluate(...)` provides a unified evaluation harness for pretrained models, checkpoints, custom policies, and classical controllers (`PIDDPController`, `MPCDPController`).

---

## Evaluation Modes & Artifacts

- **`mode="four_corner"`**: Multi-segment DP box maneuver using `DEFAULT_FOUR_CORNER_WAYPOINTS` (`(0,0,0°) → (8,0,0°) → (8,8,0°) → (0,8,0°) → (0,8,30°) → (0,0,30°)`).
- **`mode="point_to_point"`**: Single transit from `start` to `target` over `segment_time` seconds.
- **Settling Hold Criterion**: Requires holding continuously within `0.5 m` position error and `2.0°` heading error until the end of the evaluation window for at least `min_hold_time_s` (default `10.0 s`). Status is reported as `"settled"`, `"insufficient_hold_time"`, or `"not_settled"`.

!!! note "Tracking vs. Setpoint Error"
    Mean tracking errors are computed relative to the filtered reference trajectory ($\eta_d$), whereas endpoint errors and settling times are measured against the original operator setpoints ($\eta_{sp}$).

When `save_dir` is provided, AlphaDP saves:

- `signals.csv` — full `0.1 s` time series (vessel pose/velocity, reference trajectory, EKF estimates, disturbances, thrusters)
- `segment_summary.csv` — per-leg error and settling metrics
- `summary.json` & `report.txt` — machine- and human-readable summaries
- Publication-quality diagnostic PNG plots (trajectory, tracking/thrusters, EKF diagnostics, disturbances)
- Trajectory GIF animation (when `animate=True`)

Use `alphadp.plot_controller_comparison({"PPO": res_ppo, "PID": res_pid, "MPC": res_mpc}, save_dir=...)` to generate side-by-side comparison figures.

---

## Benchmark Summary (`moderate` Four-Corner, Seed `42`)

All controllers are evaluated on the nonlinear **82.8 m MSS OSV** with the **model-free 3rd-order `DPReferenceModel`** and **model-free kinematic `MarineDPEKF`** enabled uniformly:

| Controller | Trained Steps | FC Eval Reward | Mean Tracking Error (m) | Max End Setpoint Error (m) | Mean Heading Tracking Error (deg) | Thr Util (%) |
|---|---:|---:|---:|---:|---:|---:|
| PID (Pole-Placement) | — | **-12.7** | **0.370** | 0.475 | 1.18 | 54.3 |
| **PPO (Pretrained)** | 737,280 | -54.5 | 0.594 | **0.392** | **1.06** | 59.3 |
| MPC (Offset-Free QP) | — | -104.9 | 0.558 | 0.657 | 1.50 | 64.2 |
| **DDPG (Pretrained)** | 400,000 | -106.0 | 0.614 | 0.675 | 1.21 | 50.4 |
| **TD3 (Pretrained)** | 385,000 | -108.0 | 0.585 | 0.582 | 1.88 | 46.9 |
| **SAC (Pretrained)** | 560,000 | -108.6 | 0.603 | 0.695 | 1.67 | 45.0 |
| **TQC (Pretrained)** | 439,896 | -111.5 | 0.650 | 0.676 | 1.39 | 49.6 |

![Four-corner comparison of pretrained PPO, PID and MPC under moderate sea conditions](../figures/demo_four_corner.png)

---

## Rough Sea Point-to-Point Stress Test

Maneuver `[0, 0, 0°] → [10, 6, 30°]` over `120 s` under `DisturbanceConfig.rough()` (settling requires holding within `0.5 m / 2°` continuously for $\ge 10\text{ s}$):

| Controller | Final Pos Error (m) | Final Yaw Error (deg) | Settling Status | Notes |
|---|---:|---:|---|---|
| **MPC (Offset-Free QP)** | **0.173** | 1.580 | `insufficient_hold_time` | `hold=4.0 s`, solver `0/240` failures |
| **PPO (Pretrained)** | 0.483 | 0.753 | `insufficient_hold_time` | `hold=1.4 s` |
| **PID (Pole-Placement)** | 0.815 | **0.505** | `not_settled` | Exceeds `0.5 m` position tolerance at end |

![Point-to-point comparison of pretrained PPO, PID and MPC under rough sea conditions](../figures/demo_point_to_point.png)

---

## Executed Example Notebooks

All four notebooks in `examples/` are executed end-to-end with saved outputs and plots on the current decoupled architecture:

- **`examples/0_AlphaDP_Demo.ipynb`**: Path A instant pretrained PPO + GIF animation, PID vs MPC vs PPO comparisons (`moderate` four-corner & `120 s` `rough` P2P), all 5 converged pretrained DRL models benchmark, and Path B train-from-scratch PPO (`368,640` steps: `EvalRew=-136.39`, `MeanTrack=0.771 m`, `MaxEndSetpt=0.860 m`).
- **`examples/1_Custom_Reward_Design.ipynb`**: Custom rewards with `RewardBuilder` and custom Python terms (`EvalRew=-76.52`, `MeanPos=0.594 m`, `MaxEndPos=0.671 m`; moderate P2P final error `0.328 m / 0.223°`, `insufficient_hold_time`, `hold=1.1 s`).
- **`examples/2_Custom_DRL_Algorithm.ipynb`**: Gymnasium `AlphaDP-v0` / `make_vec_env`, `RESIDUAL_PPO` (`EvalRew=-167.75`, `MeanPos=0.886 m`, `MaxEndPos=1.047 m`), and a standalone custom A2C loop.
- **`examples/3_Custom_Neural_Network.ipynb`**: Built-in backbones and custom 23-dim (7 physical token groups) Multi-Head Feature-Group Attention + Gating backbone (`dp_attention`: `EvalRew=-142.13`, `MeanPos=0.696 m`, `MaxEndPos=0.596 m`).
