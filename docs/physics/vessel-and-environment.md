# Vessel & Environmental Disturbances

AlphaDP simulates a fixed, nonlinear 3-DOF **82.8 m Offshore Supply Vessel** (`MSSOSVVessel`) from Thor I. Fossen's MSS Toolbox (`osv.m` / `supply.mat`), actuated by 4 thrusters and subjected to stochastic wind, wave, and ocean current disturbances.

!!! info "Fixed Plant Design"
    The vessel geometry, hydrodynamic matrices, and thruster layout are intentionally immutable (`_VesselSpec` and `_ThrusterSpec` are frozen dataclasses). This provides a consistent, reproducible benchmark while keeping the **reference model**, **kinematic EKF**, and **DRL agents** completely model-free.

---

## 3-DOF Vessel Dynamics (`MSSOSVVessel`)

Let $\eta = [N, E, \psi]^T$ denote the NED pose (North, East, heading) and $\nu = [u, v, r]^T$ denote the body-fixed velocity (surge, sway, yaw rate) defined at the coordinate origin (CO, midships on the design waterline).

### Kinematics

$$\dot{\eta} = R(\psi)\nu, \qquad R(\psi) = \begin{bmatrix} \cos\psi & -\sin\psi & 0 \\ \sin\psi & \cos\psi & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

### Kinetics

Relative to an irrotational body-frame ocean current velocity $\nu_c = [u_c, v_c, 0]^T$, define the relative velocity $\nu_r = \nu - \nu_c$. The 3-DOF equations of motion are:

$$M \dot{\nu} + C_{RB}(\nu)\nu + C_A(\nu_r)\nu_r + D_{nl}(u_r)\nu_r = \tau_{\text{thr}} + \tau_{\text{wind}} + \tau_{\text{wave2}} + \tau_{\text{crossflow}}$$

where:

- **$M = M_{RB} + M_A$**: Total inertia matrix shifted from the center of gravity (`x_g = -5.386 m`) to CO via the transformation matrix $H$:

$$H = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & x_g \\ 0 & 0 & 1 \end{bmatrix}, \qquad M_{RB} = H^T M_{RB}^{CG} H, \qquad M_A = H^T A(\omega=0)^{CG} H$$

- **$C_{RB}(\nu)\nu$ and $C_A(\nu_r)\nu_r$**: Nonlinear rigid-body and Capytaine zero-frequency added-mass Coriolis-centripetal vectors.
- **ITTC-1957 Quadratic Surge Drag (`XuuITTC`)**: Blended with low-frequency linear surge damping ($T_1 = 60\text{ s}$):

$$d_{11,nl}(u_r) = D_{11}\exp(-3|u_r|) - X_{uu}(u_r)|u_r|, \qquad X_{uu}(u_r) = -\frac{1}{2}\rho S (1.1) C_f(\mathrm{Re})$$

with $C_f(\mathrm{Re}) = \frac{0.075}{(\log_{10}\mathrm{Re} - 2)^2}$ and $\mathrm{Re} = \max(L_{pp}|u_r|/10^{-6}, 10^5)$.
- **20-Strip Hoerner Cross-Flow Drag (`crossFlowDrag`)**: Evaluates local lateral relative velocity $v_{\text{loc}}(x_i) = v_r + r x_i$ across $N_s = 20$ strips ($C_{d,2D} = 0.80$):

$$Y_h = -\frac{1}{2}\rho T C_{d,2D} \Delta x \sum_{i=1}^{20} |v_{\text{loc}}(x_i)| v_{\text{loc}}(x_i), \qquad N_h = -\frac{1}{2}\rho T C_{d,2D} \Delta x \sum_{i=1}^{20} |v_{\text{loc}}(x_i)| v_{\text{loc}}(x_i) x_i$$

### Principal Vessel Parameters

| Parameter | Symbol | Value |
|---|---|---|
| Length between perpendiculars | $L_{pp}$ | `82.8 m` |
| Beam | $B$ | `19.2 m` |
| Design draft | $T$ | `6.0 m` |
| Displacement mass | $m$ | `6,362,208.5 kg` |
| Block coefficient | $C_B$ | `0.6489` |
| Longitudinal CG (from CO) | $x_g$ | `-5.386 m` |
| Seawater density | $\rho$ | `1025.0 kg/m³` |
| Frontal / lateral wind area | $A_{FW}$ / $A_{LW}$ | `260 m²` / `780 m²` |
| Linear damping time constants | $(T_1, T_2, T_6)$ | `(60, 30, 18) s` |
| 2D cross-flow drag coefficient | $C_{d,2D}$ | `0.80` (`20` strips) |

---

## 4-Thruster Propulsion System (`ThrusterSystem`)

Each thruster produces quadratic steady thrust $f_i = k_i |n_i| n_i$ driven by a first-order RPM lag with time constant $T_n = 1.0\text{ s}$:

$$\dot{n}_i = \frac{n_{\text{cmd},i} - n_i}{T_n}, \qquad n_{\text{cmd},i} = a_i \, n_{\max,i}, \quad a_i \in [-1, 1]$$

| # | Thruster Type | Position $(l_x, l_y)$ | Azimuth Angle | Max RPM $n_{\max}$ | Max Thrust |
|---|---|---|---|---:|---:|
| 1 | Bow tunnel | `(37.0, 0.0) m` | Sway (`T`) | `140 RPM` | `400 kN` |
| 2 | Bow tunnel | `(35.0, 0.0) m` | Sway (`T`) | `140 RPM` | `400 kN` |
| 3 | Stern azimuth (fixed) | `(-41.4, +7.0) m` | $-60^\circ$ | `150 RPM` | `420 kN` |
| 4 | Stern azimuth (fixed) | `(-41.4, -7.0) m` | $+60^\circ$ | `200 RPM` | `655 kN` |

The generalized body wrench is $\tau_{\text{thr}} = T_{\text{thr}} f$, where $T_{\text{thr}} \in \mathbb{R}^{3 \times 4}$ is the fixed thruster configuration matrix.

---

## Environmental Disturbances (`EnvironmentalDisturbanceModel`)

All angles follow the marine convention (degrees, North $= 0^\circ$, East $= 90^\circ$, direction the disturbance is **going towards**).

### 1. Wind (Blendermann-Style Aerodynamics + Gusts)

Mean wind speed and direction are perturbed by discrete Ornstein-Uhlenbeck (Gauss-Markov) processes. Using relative wind velocity $(u_{rw}, v_{rw})$ and angle $\gamma_{rw} = \mathrm{atan2}(-v_{rw}, u_{rw})$:

$$\tau_{\text{wind}} = \frac{1}{2}\rho_{\text{air}} V_{rw}^2 \begin{bmatrix} A_{FW} C_X(\gamma_{rw}) \\ A_{LW} C_Y(\gamma_{rw}) \\ A_{LW} L_{pp} C_N(\gamma_{rw}) \end{bmatrix}$$

### 2. Waves (1st-Order WF Motion & 2nd-Order Drift)

- **1st-order wave-frequency (WF) motion** $\eta_{wf}$ is added to sensor measurements via a 2nd-order linear spectrum filter with peak frequency $\omega_0 = 2\pi / T_p$ and relative damping $\zeta$:

$$\dot{\xi}_w = \eta_{wf}, \qquad \ddot{\xi}_w = -\omega_0^2 \xi_w - 2\zeta\omega_0 \eta_{wf} + K_w \dot{W}$$

where $K_w = \sigma_{wf}\sqrt{4\zeta\omega_0}$ enforces the directional RAO-scaled steady-state standard deviation $\sigma_{wf}$.

- **2nd-order mean + slowly-varying drift load** $\tau_{\text{wave2}}$ is scaled by $\frac{1}{2}\rho_w g H_s^2 (1 + \delta_{\text{drift}})$ with a bounded Gauss-Markov envelope $\delta_{\text{drift}} \in [-0.6, 0.8]$.

### 3. Ocean Current & Exact Nonlinear Equivalent Load

Current speed and direction evolve as Gauss-Markov processes in NED and are rotated into the vessel body frame $\nu_c = [V_c \cos(\beta_c - \psi), V_c \sin(\beta_c - \psi), 0]^T$.

For diagnostics and EKF/controller benchmarking, `DPSimulator` and `MSSOSVVessel.equivalent_current_load()` compute the **exact nonlinear equivalent current load**:

$$\tau_{c,\mathrm{eq}} = M \bigl( f(\eta, \nu, \tau, \nu_c) - f(\eta, \nu, \tau, 0) \bigr)$$

so the total true environmental load in the body frame is $\tau_{\text{env,true}} = \tau_{\text{wind}} + \tau_{\text{wave2}} + \tau_{c,\mathrm{eq}}$.

### Built-in Sea-State Presets (`DisturbanceConfig`)

| Preset | Wind $V_w$ (m/s) | Wave $H_s$ (m) / $T_p$ (s) | Current $V_c$ (m/s) | Randomized on Reset |
|---|---:|---:|---:|:---:|
| `calm()` | `0.0` | `0.0 / —` | `0.0` | No |
| `moderate()` | `8.0` | `1.5 / 7.5` | `0.35` | No |
| `rough()` | `14.0` | `2.8 / 9.0` | `0.60` | No |
| `training_random()` | `U(0, 10)` | `U(0, 2.0) / U(6, 10)` | `U(0, 0.45)` | Yes |

### Semi-Implicit Euler Integration

`DPSimulator` advances the plant at fixed step $\Delta t = 0.1\text{ s}$ (control interval `action_repeat * dt = 0.5 s`):

1. Evaluate current thruster forces $\tau_{\text{thr}}$ and disturbance step ($\tau_{\text{wind}}, \tau_{\text{wave2}}, \nu_c, \eta_{wf}$).
2. Integrate body velocity $\nu_{k+1} = \nu_k + \Delta t \, \dot{\nu}_k$ and NED pose $\eta_{k+1} = \eta_k + \Delta t \, R(\psi_k)\nu_{k+1}$.
3. Update propeller RPM with first-order lag.
4. Sample noisy wave-contaminated sensor measurement $y_{k+1} = \eta_{k+1} + \eta_{wf,k+1} + v_{k+1}$.
5. Step the model-free kinematic EKF observer.
