# AlphaDP

AlphaDP is the open-source Python testbed accompanying the manuscript:

> Liang Zhao, Yong Bai, and Xuanlin Chen. **AlphaDP: An Open-Source Testbed for Deep Reinforcement Learning in Marine Dynamic Positioning.**

AlphaDP helps students, researchers, and engineers develop, train, and evaluate deep reinforcement learning (DRL) controllers for marine dynamic positioning (DP) through a unified simulation and benchmarking environment.

## Key Features

- Nonlinear 82.8 m offshore supply vessel with four thrusters, wind, wave and current disturbances, reference guidance, and EKF wave filtering.
- Five built-in DRL algorithms (PPO, DDPG, TD3, SAC, TQC) with bundled pretrained policies, plus classical PID and MPC baselines.
- Gymnasium-compatible environment with customizable rewards, DRL algorithms, and PyTorch neural network backbones.
- Standardized evaluation, signal logging, trajectory visualization, and animation.

## Quick Start

**1. Install** (Python 3.10 or later)

```bash
git clone https://github.com/LiangZhao13/AlphaDP.git
cd AlphaDP
pip install -e ".[dev]"
jupyter notebook examples
```

**2. Evaluate a pretrained controller** — run in a Python or Jupyter Notebook cell.

```python
import alphadp

ppo = alphadp.load_pretrained("PPO")
result = alphadp.evaluate(
    ppo, mode="four_corner", disturbance="moderate",
    save_dir="runs/demo_ppo", animate=True, show_plots=True,
)
```

**3. Train a new controller from scratch** (optional).

```python
result = alphadp.train(algo="PPO", total_steps=368_640, save_dir="runs/ppo_scratch")
alphadp.evaluate(
    result.best_model_path, mode="four_corner", disturbance="moderate",
    save_dir="runs/ppo_scratch/evaluation", show_plots=True,
)
```

Switch `algo` to `"DDPG"`, `"TD3"`, `"SAC"`, or `"TQC"` to try a different algorithm. The notebooks below provide complete workflows, including training settings and classical controller comparisons.

## Example Notebooks

All four notebooks use the same nonlinear 3-DOF, 82.8 m MSS offshore supply vessel, with four independently commanded thrusters, a third-order reference model, and a 15-state wave-filtering EKF. DRL agents receive a 23-dimensional observation and output four normalized thruster-speed commands. The figures below are saved outputs from these demonstration notebooks.

### 0. AlphaDP Demo

[0_AlphaDP_Demo.ipynb](examples/0_AlphaDP_Demo.ipynb) — A complete introduction to AlphaDP's training and evaluation workflow.

- **Algorithms and models:** Load the bundled PPO policy, compare it with multivariable pole-placement PID and offset-free QP-MPC controllers, and evaluate all five pretrained algorithms (PPO, DDPG, TD3, SAC, TQC). The notebook also trains a new PPO agent from scratch for 368,640 steps using the standard actor-critic architecture (two 256-unit Tanh hidden layers per network).
- **Reward:** Use the default dense DP reward, incorporating position and heading tracking errors, progress and station-holding bonuses, velocity tracking errors, squared control effort, and action smoothness.
- **Evaluation:** Conduct a 300 s four-corner maneuver in moderate seas and a 120 s point-to-point maneuver in rough seas, with trajectory comparison, tracking errors, and thruster diagnostics.

![Four-corner comparison of pretrained PPO, PID and MPC under moderate sea conditions](docs/figures/demo_four_corner.png)

![Point-to-point comparison of pretrained PPO, PID and MPC under rough sea conditions](docs/figures/demo_point_to_point.png)

### 1. Custom Reward Design

[1_Custom_Reward_Design.ipynb](examples/1_Custom_Reward_Design.ipynb) — Demonstrates how to tailor the reward function without modifying the simulator or learning algorithm.

- **Custom reward:** Build `energy_saving_dp` with `RewardBuilder`, strengthening position and heading tracking and station holding while replacing the default squared-action effort penalty with a cubic normalized thruster-speed power proxy (`power_cubic`, weight 0.05). Increase the action-smoothness weight from 0.05 in the default reward to 0.07 to discourage abrupt thruster commands.
- **Algorithm and model:** Train standard PPO with its default MLP actor-critic for 491,520 steps under randomized wind, wave, and current disturbances. The notebook also shows how to add a custom speed-limit penalty or define a standalone Python reward function.
- **Evaluation:** Test the trained custom-reward policy on moderate-sea four-corner and 80 s point-to-point maneuvers. The figure shows its four-corner trajectory.

<img src="docs/figures/custom_reward_four_corner.png" alt="Four-corner trajectory of PPO with a custom reward" width="650">

### 2. Custom DRL Algorithm

[2_Custom_DRL_Algorithm.ipynb](examples/2_Custom_DRL_Algorithm.ipynb) — Demonstrates native algorithm extension and direct integration with the Gymnasium environment.

- **Native extension:** Register `RESIDUAL_PPO` as a subclass of `PPOAgent`. Retain the PPO update rule while replacing the standard actor and critic with 256-dimensional residual networks using skip connections, LayerNorm, and SiLU activations. Train the registered agent for 368,640 steps via the standard AlphaDP training API.
- **External training loop:** Implement a compact standalone A2C example with two 128-unit Tanh hidden layers, using the Gymnasium vectorized environment and passing the PyTorch policy directly to the evaluator. This illustrates interoperability rather than a tuned benchmark controller.
- **Reward and evaluation:** Both approaches use the default DP reward (the standalone A2C loop scales the reward for training). The residual PPO policy is evaluated on moderate-sea four-corner and 80 s point-to-point maneuvers. The figure shows its reward and tracking-error learning curves.

![Training rewards and tracking errors for the custom residual PPO algorithm](docs/figures/custom_algorithm_training.png)

### 3. Custom Neural Network

[3_Custom_Neural_Network.ipynb](examples/3_Custom_Neural_Network.ipynb) — Demonstrates neural network customization independently of the DRL algorithm and reward function.

- **Custom model:** Register `dp_attention`, a feature-group multi-head self-attention backbone. It splits the 23-dimensional observation into seven physical groups: coarse and fine pose errors, body velocity, reference velocity, normalized thruster speeds, previous actions, and EKF acceleration estimates. Each group is projected into a 32-dimensional token, processed by four-head self-attention, and combined using gated fusion and a residual shortcut.
- **Algorithm and reward:** Train PPO with the custom attention backbone for 368,640 steps, retaining the default dense DP reward and PPO training logic. The notebook also verifies that the backbone can be instantiated with all five built-in DRL algorithms.
- **Evaluation:** Compare the trained policy against the reference trajectory in moderate-sea four-corner and 80 s point-to-point maneuvers. The figure shows the point-to-point trajectory.

<img src="docs/figures/custom_backbone_point_to_point.png" alt="Point-to-point trajectory of PPO with a custom attention backbone" width="650">

## Contact

[l.zhao@zju.edu.cn](mailto:l.zhao@zju.edu.cn)
