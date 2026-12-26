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

The following figures are saved outputs from the example notebooks in this repository, illustrating typical simulation and training workflows.

### 0. AlphaDP Demo

[0_AlphaDP_Demo.ipynb](examples/0_AlphaDP_Demo.ipynb) — Evaluate pretrained policies, compare PPO with PID and MPC, and train a DRL controller from scratch.

![Four-corner comparison of pretrained PPO, PID and MPC under moderate sea conditions](docs/figures/demo_four_corner.png)

![Point-to-point comparison of pretrained PPO, PID and MPC under rough sea conditions](docs/figures/demo_point_to_point.png)

### 1. Custom Reward Design

[1_Custom_Reward_Design.ipynb](examples/1_Custom_Reward_Design.ipynb) — Define and train with a custom reward function.

<img src="docs/figures/custom_reward_four_corner.png" alt="Four-corner trajectory of PPO with a custom reward" width="650">

### 2. Custom DRL Algorithm

[2_Custom_DRL_Algorithm.ipynb](examples/2_Custom_DRL_Algorithm.ipynb) — Integrate custom algorithms through the native registry or the Gymnasium interface.

![Training rewards and tracking errors for the custom residual PPO algorithm](docs/figures/custom_algorithm_training.png)

### 3. Custom Neural Network

[3_Custom_Neural_Network.ipynb](examples/3_Custom_Neural_Network.ipynb) — Register a custom attention-based backbone and use it within an existing DRL algorithm.

<img src="docs/figures/custom_backbone_point_to_point.png" alt="Point-to-point trajectory of PPO with a custom attention backbone" width="650">

## Contact

[l.zhao@zju.edu.cn](mailto:l.zhao@zju.edu.cn)
