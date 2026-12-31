# DRL Algorithms & Pretrained Zoo

AlphaDP provides a unified training and inference interface for five continuous-control Deep Reinforcement Learning algorithms—`PPO`, `TD3`, `SAC`, `DDPG`, and `TQC`—alongside five bundled converged pretrained checkpoints trained on the decoupled MSS OSV environment.

---

## Observation & Action Space

All DRL agents operate at control interval $\Delta t_{\text{ctrl}} = \Delta t \times \text{action\_repeat} = 0.5\text{ s}$ with **`obs_dim = 23`** and **`act_dim = 4`**.

### 23-Dimensional Body-Frame Observation (`build_observation`)

Let $e_b = R(\hat{\psi})^T (\eta_d - \hat{\eta}) = [e_{x,b}, e_{y,b}, e_\psi]^T$ be the reference tracking error rotated into the vessel's body frame (with wrapped yaw error $e_\psi = \mathrm{ssa}(\psi_d - \hat{\psi})$).

| Indices | Feature | Formula / Scaling | Bounds |
|---|---|---|---|
| `0:2` | Coarse body position error | $[e_{x,b}, e_{y,b}] / 10.0$ | `[-3, 3]` |
| `2` | Coarse heading error | $e_\psi / (\pi / 4)$ | `[-4, 4]` |
| `3:5` | Fine body position error | $\tanh([e_{x,b}, e_{y,b}] / 1.0)$ | `(-1, 1)` |
| `5` | Fine heading error | $\tanh(e_\psi / 5^\circ)$ | `(-1, 1)` |
| `6:9` | Estimated body velocity $\hat{\nu}$ | $[\hat{u}/1.5,\; \hat{v}/1.0,\; \hat{r}/0.1]$ | `[-4, 4]` |
| `9:12` | Desired body velocity $\nu_d^b$ | $[u_d^b/1.5,\; v_d^b/1.0,\; r_d^b/0.1]$ | `[-4, 4]` |
| `12:16` | Normalized thruster RPM | $n_i / n_{\max,i}$ | `[-1, 1]` |
| `16:20` | Previous action command | $a_{t-1}$ | `[-1, 1]` |
| `20:23` | Normalized EKF body acceleration | $\hat{a}_{\text{body}} / [0.05, 0.05, 0.01]$ | `[-3, 3]` |

!!! note "Decoupled Acceleration Features"
    Indices `20:23` carry the kinematic EKF's body-frame acceleration estimate scaled by `ACCEL_OBS_SCALE = [0.05, 0.05, 0.01]`, replacing older model-based disturbance force/moment estimates. (`BIAS_OBS_SCALE` is retained as a backward-compatible alias.)

### 4-Dimensional Action Space

Continuous normalized RPM commands $a_t \in [-1, 1]^4$, mapped linearly to commanded thruster RPM $n_{\text{cmd},i} = a_{t,i}\, n_{\max,i}$ for the two bow tunnel thrusters and two fixed stern azimuth thrusters.

---

## Default Dense Reward (`RewardConfig`)

Let $\nu_e = \nu - \nu_d^b = [u_e, v_e, r_e]^T$, $v_{\text{lin}} = \sqrt{u_e^2 + v_e^2}$, $v_{\text{yaw}} = |r_e|$, $d_t = \|\eta_{t,1:2} - \eta_{d,t,1:2}\|_2$, and $\theta_t = |\mathrm{ssa}(\psi_t - \psi_{d,t})|$. The default reward per `0.5 s` control step is:

$$r_t = r_{\text{pos}} + r_{\text{yaw}} + r_{\text{prog}} + r_{\text{hold}} + r_{\text{vel}} + r_{\text{energy}} + r_{\text{smooth}}$$

- **Position & Heading Penalties**:
  $r_{\text{pos}} = -0.18\, d_t - 0.30\,(1 - e^{-d_t / 1.0})$, $\quad r_{\text{yaw}} = -0.80\,\theta_t - 0.25\,(1 - e^{-\theta_t / 0.15})$
- **Progress Shaping**:
  $r_{\text{prog}} = 0.80\,(d_{t-1} - d_t) + 2.00\,(\theta_{t-1} - \theta_t)$
- **Precision Station-Holding Bonus**:
  $r_{\text{hold}} = 0.60\,\exp\!\left(-\left(\frac{d_t}{0.6}\right)^2 - \left(\frac{\theta_t}{4^\circ}\right)^2\right)\exp\!\left(-\frac{v_{\text{lin}}}{0.3} - \frac{v_{\text{yaw}}}{0.03}\right)$
- **Velocity, Energy & Smoothness Penalties**:
  $r_{\text{vel}} = -0.05(u_e^2 + v_e^2) - 0.50\, r_e^2$, $\quad r_{\text{energy}} = -0.04\,\mathrm{mean}(a_t^2)$, $\quad r_{\text{smooth}} = -0.05\,\mathrm{mean}((a_t - a_{t-1})^2)$

Safety bound violations (`max_dist_m=25.0`, `max_lin_vel_mps=4.0`, `max_yaw_vel_radps=0.4`) incur `termination_penalty = 10.0`.

---

## Training with `alphadp.train()`

```python
import alphadp

result = alphadp.train(
    algo="SAC",                 # "PPO", "TD3", "SAC", "DDPG", "TQC", or custom class
    total_steps=400_000,
    seed=42,
    save_dir="runs/sac_run",
    eval_disturbance="moderate",
    device="auto",              # "auto", "cpu", or "cuda"
)
```

Training saves artifacts in real time (surviving Ctrl+C interrupts) inside `save_dir`:

- `best_model.pt` — checkpoint with highest periodic four-corner evaluation reward
- `last_model.pt` — most recent training checkpoint
- Training and evaluation CSV/JSON logs plus generated learning curve plots

---

## Pretrained Model Zoo (`alphadp.pretrained_zoo`)

Five converged checkpoints are bundled under `alphadp/pretrained/` with metadata in `manifest.json` (`reference_model: "3rd-order-model-free"`, `ekf: "kinematic-model-free"`).

```python
import alphadp

# List bundled algorithms
print(alphadp.list_pretrained())
# ['PPO', 'TQC', 'DDPG', 'SAC', 'TD3']

# Inspect manifest metadata
print(alphadp.get_pretrained_info("PPO"))

# Load agent ready for evaluation (already in eval mode)
agent, meta = alphadp.load_pretrained("PPO", device="cpu", return_metadata=True)
```

| Algorithm | File | Trained Steps | Best Step | Eval Reward | Mean Pos Err (m) | Max End Err (m) | Mean Yaw Err (deg) |
|---|---|---:|---:|---:|---:|---:|---:|
| `PPO` | `ppo.pt` | 737,280 | 552,960 | -54.47 | 0.594 | 0.392 | 1.063 |
| `DDPG` | `ddpg.pt` | 400,000 | 380,000 | -105.99 | 0.614 | 0.675 | 1.212 |
| `TD3` | `td3.pt` | 385,000 | 385,000 | -108.04 | 0.585 | 0.582 | 1.883 |
| `SAC` | `sac.pt` | 560,000 | 510,000 | -108.65 | 0.603 | 0.695 | 1.667 |
| `TQC` | `tqc.pt` | 439,896 | 425,000 | -111.48 | 0.650 | 0.676 | 1.393 |
