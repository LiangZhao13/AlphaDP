# AlphaDP

**A Python Testbed for Deep Reinforcement Learning in Marine Dynamic Positioning**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-0081A5)](https://gymnasium.farama.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](examples/)
[![Docs](https://img.shields.io/badge/Docs-MkDocs%20Material-526CFE?logo=materialformkdocs&logoColor=white)](https://liangzhao13.github.io/AlphaDP/)
[![License](https://img.shields.io/badge/License-Academic%20%2F%20Non--Commercial-blue)](LICENSE)

## Overview

AlphaDP is a source-available Python research and educational testbed for deep reinforcement learning (DRL) in marine dynamic positioning (DP). It provides a unified simulation, training, and evaluation framework for investigating learning-based DP control and comparing it with established conventional control methods.

The project is designed for students, researchers, and engineers conducting non-commercial academic research and education. Its modular architecture supports both immediate experimentation with pretrained controllers and the development of new reward functions, learning algorithms, and neural network architectures.

## Citation

If you use AlphaDP in academic work, please cite the accompanying manuscript and acknowledge the repository:

> Liang Zhao, Yong Bai, Xuanlin Chen, and Jeom Kee Paik. **AlphaDP: An Open-Source Testbed for Deep Reinforcement Learning in Marine Dynamic Positioning.** Manuscript.

Repository: [github.com/LiangZhao13/AlphaDP](https://github.com/LiangZhao13/AlphaDP)

## Key Features

- **Marine simulation:** Nonlinear three-degree-of-freedom (3-DOF) dynamics of an 82.8 m offshore supply vessel (OSV), based on the Marine Systems Simulator (MSS), with four thrusters and wind, wave, and current disturbances.
- **Reference generation and state estimation:** A third-order reference model and an extended Kalman filter (EKF) for wave filtering.
- **Learning-based control:** Five built-in DRL algorithms (PPO, DDPG, TD3, SAC, and TQC), including pretrained policies for immediate evaluation.
- **Classical benchmarks:** Multivariable PID and model predictive control (MPC) for comparative studies.
- **Extensibility:** A Gymnasium-compatible environment with configurable rewards, custom DRL algorithms, and PyTorch neural network backbones.
- **Evaluation and visualization:** Standardized maneuvering scenarios, signal logging, trajectory visualization, animations, and performance diagnostics.

## Software Requirements

The following minimum versions are specified in [`pyproject.toml`](pyproject.toml).

| Component | Minimum version | Purpose |
| --- | --- | --- |
| Python | 3.10 | Runtime |
| PyTorch | 2.0 | Neural networks and DRL |
| Gymnasium | 0.29 | Reinforcement learning interface |
| NumPy | 1.24 | Numerical computation |
| SciPy | 1.10 | Scientific computation |
| pandas | 2.0 | Data processing |
| Matplotlib | 3.7 | Visualization |
| Jupyter | 1.0 (dev extra) | Interactive example notebooks |

## Installation

Clone the repository and install AlphaDP in an isolated Python environment:

```bash
git clone https://github.com/LiangZhao13/AlphaDP.git
cd AlphaDP
python -m venv .venv
```

Activate the environment:

- Linux / macOS: `source .venv/bin/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`

Install AlphaDP and the notebook/testing dependencies:

```bash
python -m pip install -e ".[dev]"
```

Launch the interactive notebooks:

```bash
jupyter notebook examples
```

## Documentation

Full documentation (built with **MkDocs Material**, featuring sidebar navigation, full-text search, MathJax LaTeX equations, and syntax highlighting) lives in [`docs/`](docs/) and is auto-deployed via GitHub Actions:

- **Online Docs**: <https://liangzhao13.github.io/AlphaDP/>
- **Source Markdown**: [`docs/`](docs/) and [`mkdocs.yml`](mkdocs.yml)
- **Local Preview**:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```

## Quick Start

**1. Evaluate a pretrained controller.** Run the following in Python or a Jupyter Notebook cell.

```python
import alphadp

ppo = alphadp.load_pretrained("PPO")
result = alphadp.evaluate(
    ppo, mode="four_corner", disturbance="moderate",
    save_dir="runs/demo_ppo", animate=True, show_plots=True,
)
```

**2. Train a new controller from scratch** (optional).

```python
result = alphadp.train(algo="PPO", total_steps=368_640, save_dir="runs/ppo_scratch")
alphadp.evaluate(
    result.best_model_path, mode="four_corner", disturbance="moderate",
    save_dir="runs/ppo_scratch/evaluation", show_plots=True,
)
```

Switch `algo` to `"DDPG"`, `"TD3"`, `"SAC"`, or `"TQC"` to try a different algorithm. The notebooks below provide complete workflows, including training settings and classical controller comparisons.

## Example Notebooks

All four example notebooks use a common nonlinear 3-DOF, 82.8 m MSS offshore supply vessel, with four independently commanded thrusters, a third-order reference model, and a 15-state wave-filtering EKF. DRL agents receive a 23-dimensional observation and output four normalized thruster-speed commands. The figures below are saved outputs from these demonstration notebooks.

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

## Repository Structure

```text
AlphaDP/
├── alphadp/
│   ├── algorithms/      # DRL agents and neural network backbones
│   ├── controllers/     # Classical DP controllers and thrust allocation
│   ├── envs/            # DP environments, observations, and rewards
│   ├── evaluation/      # Evaluation, plotting, and animation
│   ├── physics/         # Vessel dynamics, disturbances, reference model, and EKF
│   ├── pretrained/      # Pretrained policies and their metadata
│   └── training/        # Training workflow
├── examples/            # Interactive Jupyter notebooks
├── docs/                # MkDocs Material documentation site and figures
├── tests/               # Automated tests
├── .github/workflows/   # GitHub Actions auto-deployment for docs
├── mkdocs.yml           # MkDocs Material configuration
├── pyproject.toml       # Package metadata and dependencies
└── LICENSE              # Academic-use license and third-party notice
```

To run the tests after installation:

```bash
python -m pytest tests
```

## Acknowledgments

AlphaDP gratefully acknowledges the developers and contributors of the following open-source projects, whose work provides the foundations for marine simulation, scientific computing, and reinforcement learning:

| Project | Contribution to AlphaDP |
| --- | --- |
| [Marine Systems Simulator (MSS)](https://github.com/cybergalactic/MSS) | Hydrodynamic modeling and the nonlinear offshore supply vessel model; special thanks to Thor I. Fossen and the MSS contributors. |
| [PyTorch](https://github.com/pytorch/pytorch) | Neural network implementation and optimization. |
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Standardized reinforcement learning environment interface. |
| [NumPy](https://github.com/numpy/numpy) and [SciPy](https://github.com/scipy/scipy) | Numerical methods and scientific computing. |
| [pandas](https://github.com/pandas-dev/pandas) and [Matplotlib](https://github.com/matplotlib/matplotlib) | Data processing, performance analysis, and visualization. |
| [Jupyter Notebook](https://github.com/jupyter/notebook) | Interactive tutorials and reproducible experimentation. |

We thank the maintainers and broader open-source scientific software community for their continued contributions. Third-party components remain under their respective licenses; the applicable MSS MIT notice is included in the [LICENSE](LICENSE) file.

## Contact

For academic collaboration, technical inquiries, or separate licensing arrangements, contact [l.zhao@zju.edu.cn](mailto:l.zhao@zju.edu.cn).

## License

AlphaDP's original software, documentation, examples, and pretrained models are made available under the **AlphaDP Academic Non-Commercial License**.

Use, reproduction, modification, and redistribution of AlphaDP's original materials are permitted for non-commercial academic research and education, subject to the conditions in the [LICENSE](LICENSE) file. Commercial use, proprietary product integration, and operational or commercial deployment are not authorized under this license. Such use requires separate prior written permission from the relevant copyright holders.

Third-party materials remain subject to their respective licenses. AlphaDP is source-available, not distributed under an OSI-approved open-source license. The software is intended for research and simulation, and is not certified for real-world vessel control.

Copyright (c) 2026 AlphaDP authors and contributors.
