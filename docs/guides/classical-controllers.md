# Classical Controllers (PID & MPC)

To benchmark DRL policies fairly under identical plant dynamics, disturbances, reference trajectories, and EKF feedback, `alphadp.controllers` provides two classical marine DP baselines sharing a common bounded thrust allocator.

---

## Thrust Allocator (`ThrustAllocator`)

Maps a desired 3-DOF generalized body wrench $\tau_d = [X_d, Y_d, N_d]^T$ onto the 4 fixed MSS OSV thrusters via box-constrained weighted least squares (`scipy.optimize.lsq_linear`):

$$\min_{u \in [-u_{\max}, u_{\max}]} \; \|W_\tau (T_{\text{thr}} u - \tau_d)\|_2^2 + \lambda \|u \oslash u_{\max}\|_2^2$$

where $W_\tau = \mathrm{diag}(1 / \tau_{\text{scale}})$ normalizes each DOF by its characteristic maximum wrench, and $\lambda = 10^{-4}$ regularizes thrust effort. Each allocated force $u_i$ is inverted to a normalized RPM command:

$$a_i = \mathrm{clip}\!\left(\frac{\mathrm{sign}(u_i)\sqrt{|u_i|/k_i}}{n_{\max,i}},\; -1,\; 1\right)$$

---

## Nonlinear MIMO PID (`PIDDPController`)

Follows Fossen's MIMO pole-placement design (`Algorithm 15.2`) using the vessel's inertia $M$ and low-frequency linear damping $D$:

$$K_p = \mathrm{diag}(M_{ii}\omega_{n,i}^2), \qquad K_d = \mathrm{diag}\!\left(\max\bigl(2\zeta_i\omega_{n,i}M_{ii} - D_{ii},\; 0.25 \cdot 2\zeta_i\omega_{n,i}M_{ii}\bigr)\right), \qquad K_i = \mathrm{diag}(k_{i,\text{scale}} K_{p,ii}\omega_{n,i})$$

### Control Law

With body-frame reference velocity $\nu_d^b$ and acceleration $\dot{\nu}_d^b$ supplied by `DPReferenceModel`:

$$\tau_d = R(\hat{\psi})^T (K_p e_{\mathrm{ned}} + K_i z_{\mathrm{int}}) - K_d (\hat{\nu} - \nu_d^b) + M \dot{\nu}_d^b + D \nu_d^b - b_{\text{body}}$$

Includes bounded integral anti-windup (`int_limit_frac = 0.45`) and optional EKF bias feedforward (`use_ekf_bias_ff`, default `False` since the kinematic EKF outputs net acceleration rather than pure disturbance force).

```python
import alphadp

pid = alphadp.PIDDPController(
    wn=(0.26, 0.26, 0.26),
    zeta=(0.95, 0.95, 1.00),
    ki_scale=0.25,
)
res = alphadp.evaluate(pid, mode="four_corner", disturbance="moderate")
```

---

## Offset-Free Box-QP MPC (`MPCDPController`)

`MPCDPController` solves a condensed linear-quadratic optimal control problem at each control step (`dt = 0.5 s`) over normalized wrenches $v = \tau / \tau_{\text{scale}} \in [-v_{\lim}, v_{\lim}]^3$:

- **State**: $x_0 = [e_b^T,\; (\hat{\nu} - \nu_d^b)^T]^T \in \mathbb{R}^6$
- **Prediction & Control Horizons**: `horizon = 30` (`15 s` lookahead), move-blocked `control_horizon = 6`
- **Offset-Free Disturbance Compensation**: Incorporates a bounded NED integral disturbance estimator activated near setpoint ($d < 3.0\text{ m}$, $|\psi| < 15^\circ$), optional low-pass filtered EKF bias feedforward, and smooth reference feedforward shift $\tau_{ff} = M\dot{\nu}_d^b + D\nu_d^b$.
- **Solver & Conditioning**: Diagonally preconditioned Hessian $H_s$ solved with analytical gradient via warm-started `scipy.optimize.minimize(..., method="L-BFGS-B")` subject to box bounds `wrench_limit_frac = 0.85`.
- **Telemetry**: Tracks `solve_count`, `solve_fail_count`, `last_solve_success`, `last_solve_status`, `last_solve_nit`, and `last_solve_message`.

```python
import alphadp

mpc = alphadp.MPCDPController(
    dt=0.5,
    horizon=30,
    control_horizon=6,
    wrench_limit_frac=0.85,
)
res = alphadp.evaluate(mpc, mode="four_corner", disturbance="moderate")
print(f"MPC failures: {mpc.solve_fail_count}/{mpc.solve_count}")
```
