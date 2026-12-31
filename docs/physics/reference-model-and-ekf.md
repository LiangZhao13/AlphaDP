# Model-Free Reference Model & Kinematic EKF

A core design principle of the current AlphaDP architecture is **complete hydrodynamic decoupling** between the simulated vessel plant (`MSSOSVVessel`) and the guidance/observer stack. Neither `DPReferenceModel` nor `MarineDPEKF` depends on the vessel inertia matrix $M$, damping matrix $D$, or thruster configuration $T_{\text{thr}}$.

---

## 3rd-Order Reference Model (`DPReferenceModel`)

Instead of feeding raw step changes $\eta_{sp}$ directly to controllers, AlphaDP generates smooth, critically damped, zero-overshoot reference trajectories $(\eta_d, \dot{\eta}_d, \ddot{\eta}_d)$ parameterized purely by configurable engineering limits in `ReferenceModelConfig`.

### Transfer Dynamics & Error Saturation

For each DOF with natural frequency $\omega_n$, the critically damped 3rd-order filter has characteristic polynomial $(s + \omega_n)^3$:

$$\dddot{\eta}_d = \omega_n^3 \, e_{\mathrm{eff}} - 3\omega_n^2 \, \dot{\eta}_d - 3\omega_n \, \ddot{\eta}_d$$

where the raw setpoint error $e = \mathrm{ssa}(\eta_{sp} - \eta_d)$ is saturated so the steady-state filter speed respects $v_{\max}$ with zero overshoot:

$$e_{\max,xy} = \frac{3 v_{\max,xy}}{\omega_{n,xy}}, \qquad e_{\max,\psi} = \frac{3 v_{\max,\psi}}{\omega_{n,\psi}}$$

Translational acceleration and velocity are radially clamped to `a_max_xy` and `v_max_xy` (yaw clamped to `a_max_psi` and `v_max_psi`). After clamping, the stored NED acceleration is updated consistently with the discrete velocity increment:

$$\ddot{\eta}_{d,\mathrm{eff}} = \frac{\dot{\eta}_{d,k+1} - \dot{\eta}_{d,k}}{\Delta t}$$

### Uniform Body-Frame Projection

All controllers (DRL, PID, and MPC) receive desired velocity and acceleration expressed in the **vessel's current body frame** at heading $\psi$:

$$\nu_d^b = R(\psi)^T \dot{\eta}_d$$

$$\dot{\nu}_d^b = R(\psi)^T \ddot{\eta}_d - S(r)\nu_d^b, \qquad S(r) = \begin{bmatrix} 0 & -r & 0 \\ r & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}$$

- **DRL agents** receive $\nu_d^b$ inside observation indices `[9:12]` and are rewarded for tracking $\nu - \nu_d^b$.
- **PID and MPC** track $(\eta_d, \nu_d^b)$ and apply dynamic feedforward $\tau_{ff} = M\dot{\nu}_d^b + D\nu_d^b$.

### Default Engineering Parameters (`ReferenceModelConfig`)

| Field | Default Value | Description |
|---|---:|---|
| `enabled` | `True` | Enable 3rd-order reference smoothing |
| `wn_xy` | `0.199 rad/s` | Translational natural frequency |
| `wn_psi` | `0.201 rad/s` | Heading natural frequency |
| `v_max_xy` | `0.80 m/s` | Maximum translational reference speed |
| `v_max_psi` | `4.0 deg/s` (`0.0698 rad/s`) | Maximum yaw reference rate |
| `a_max_xy` | `0.0474 m/s²` | Maximum translational reference acceleration |
| `a_max_psi` | `0.465 deg/s²` (`0.00812 rad/s²`) | Maximum yaw reference acceleration |

---

## 15-State Model-Free Kinematic EKF (`MarineDPEKF`)

`MarineDPEKF` performs simultaneous **1st-order wave filtering** and **low-frequency pose/velocity/acceleration estimation** without requiring $M$, $D$, or thruster force inputs $\tau_{\text{thr}}$.

### State Vector

$$x = \begin{bmatrix} \xi_w \\ \eta_w \\ \eta \\ \nu \\ a_{\mathrm{ned}} \end{bmatrix} \in \mathbb{R}^{15}$$

| Indices | Symbol | Frame | Physical Meaning |
|---|---|---|---|
| `0:3` | $\xi_w$ | NED | Wave filter auxiliary state |
| `3:6` | $\eta_w$ | NED | 1st-order wave-frequency (WF) motion estimate |
| `6:9` | $\eta = [N, E, \psi]^T$ | NED | Low-frequency (LF) vessel pose estimate |
| `9:12` | $\nu = [u, v, r]^T$ | Body | Low-frequency (LF) vessel velocity estimate |
| `12:15` | $a_{\mathrm{ned}} = [a_N, a_E, a_\psi]^T$ | NED | Low-frequency acceleration (Singer process) |

### Process & Measurement Model

The continuous-time process dynamics combine a 2nd-order linear wave harmonic oscillator with a rigid-body kinematic Singer-acceleration model (time constant $T_a = 15.0\text{ s}$):

$$\begin{aligned} \dot{\xi}_w &= \eta_w \\ \dot{\eta}_w &= -\omega_0^2 \xi_w - 2\lambda\omega_0 \eta_w + w_w \\ \dot{\eta} &= R(\psi)\nu \\ \dot{\nu} &= R(\psi)^T a_{\mathrm{ned}} - S(r)\nu + w_\nu \\ \dot{a}_{\mathrm{ned}} &= -\frac{1}{T_a} a_{\mathrm{ned}} + w_a \end{aligned}$$

The position/heading measurement model observes the sum of low-frequency and wave-frequency pose corrupted by Gaussian GNSS/gyro noise $v \sim \mathcal{N}(0, R)$:

$$y = Hx + v = \eta + \eta_w + v$$

When `EKFConfig.wave_filtering=False`, the $\eta_w$ block in $H$ is disabled.

### Numerical Formulation

- **Discretized Analytical Jacobian**: $F = I_{15} + \Delta t \, A(x)$, linearized analytically at the current state estimate (including all $\partial/\partial\psi$, $\partial/\partial\nu$, and $\partial/\partial a_{\mathrm{ned}}$ cross terms).
- **Wrapped Yaw Innovation**: $\tilde{y}_\psi = \mathrm{ssa}(y_\psi - \hat{y}_\psi)$ prevents $\pm \pi$ discontinuities.
- **Joseph-Form Covariance Update**:

$$P_{k|k} = (I - K H) P_{k|k-1} (I - K H)^T + K R K^T$$

enforces symmetry and positive semi-definiteness across long simulations.

- **Body-Frame Acceleration Output**: The observer exposes `accel_body_hat` $= R(\hat{\psi})^T \hat{a}_{\mathrm{ned}}$, fed into indices `[20:23]` of the 23-dim DRL observation (scaled by `ACCEL_OBS_SCALE = [0.05, 0.05, 0.01]`).

### Default Observer Parameters (`EKFConfig`)

| Field | Default Value | Description |
|---|---:|---|
| `enabled` | `True` | Enable EKF state feedback (otherwise raw noisy sensor + true velocity) |
| `wave_filtering` | `True` | Include 2nd-order WF states in $H$ |
| `wave_omega0` | `None` | Auto-derived from $2\pi / T_p$ when `None` |
| `wave_lambda` | `0.10` | Linear wave filter relative damping |
| `accel_time_constant` | `15.0 s` | Singer acceleration correlation time $T_a$ |
| `measurement_std` | `(0.01, 0.01, 0.0001)` | GNSS/gyro noise std (`[m, m, rad]`) |
| `q_wave` | `(0.18, 0.18, 0.006)` | WF process noise std |
| `q_nu` | `(0.15, 0.15, 0.015)` | Body velocity process noise std |
| `q_accel` | `(0.015, 0.015, 0.003)` | Singer acceleration process noise std |

!!! tip "Why Decoupling Matters"
    Because the kinematic EKF does not depend on $M$, $D$, or thruster forces, changing hydrodynamic assumptions or experiencing unmodeled thruster degradation does not corrupt the observer equations. The trade-off is that `a_ned` represents total net kinematic acceleration (thrusters + environment + damping combined) rather than pure isolated environmental disturbance force.
