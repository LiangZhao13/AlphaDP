# AlphaDP

AlphaDP is a reinforcement learning platform for vessel dynamic positioning (DP). It provides a Gymnasium-compatible simulation environment, configurable vessel and disturbance models, built-in deep reinforcement learning algorithms, and extension interfaces for custom rewards, custom algorithms, and custom neural network architectures.

The platform is designed for rapid prototyping, reproducible training, and algorithm comparison in DP control tasks. It can be used to train an agent to move a vessel from an initial state to a target position and heading while considering positioning accuracy, heading control, velocity suppression, thruster usage, and energy-related penalties.

## Main features

- **Gymnasium-compatible DP environment**: `DPDirectRLEnv` provides a standard reinforcement learning interface with `reset()` and `step()`.
- **Three-degree-of-freedom vessel model**: the default vessel model describes horizontal-plane motion in surge, sway, and yaw.
- **Thruster-based action interface**: the action is mapped to propeller revolutions or normalized thruster commands.
- **Configurable task settings**: target position, initial state, current, wind, wave, episode length, and success criteria can be modified through yaml files or Python dictionaries.
- **Built-in reward design**: the default reward considers position error, heading error, progress, velocity, thruster usage, smoothness, and energy-related terms.
- **Built-in algorithms**: SAC, TD3, DDPG, and TQC are supported through Stable-Baselines3 and sb3-contrib.
- **Custom reward interface**: users can define task-specific reward functions by passing a `custom_reward_factory`.
- **Custom algorithm interface**: users can register their own algorithm class or factory without rewriting the training pipeline.
- **Custom neural network interface**: users can provide custom policy classes or feature extractors for actor-critic learning.
- **Unified training entry**: `train_drl()` loads the configuration, creates environments, builds the algorithm, sets callbacks, trains the model, and saves results.
- **Evaluation utilities**: single-target evaluation and plotting tools are provided for testing trained models.

## Project structure

```text
alphadp/
├── configs/
│   ├── default_env.yaml
│   ├── default_reward.yaml
│   ├── default_success.yaml
│   └── default_training.yaml
├── env/
│   ├── dp_env.py
│   ├── vessel.py
│   ├── thruster.py
│   ├── disturbance.py
│   ├── reward.py
│   ├── success.py
│   └── utils.py
├── evaluation/
│   ├── metrics.py
│   ├── plotting.py
│   └── single_target_eval.py
└── training/
    ├── algorithm_factory.py
    ├── callbacks.py
    └── train.py
```

## Installation

AlphaDP currently works as a source-code package. Put the `alphadp` folder in your project root and run Python scripts or notebooks from that root directory.

Create a clean Python environment and install the main dependencies:

```bash
conda create -n alphadp python=3.10 -y
conda activate alphadp

pip install numpy scipy matplotlib pyyaml gymnasium torch stable-baselines3 sb3-contrib
```

For Jupyter notebook examples, also install:

```bash
pip install notebook ipykernel
python -m ipykernel install --user --name alphadp --display-name "Python (alphadp)"
```

## Quick start

The quickest way to use AlphaDP is to run the provided Jupyter notebook examples from the project root directory. These notebooks demonstrate the standard training and evaluation workflow, as well as the extension interfaces for custom rewards, algorithms, and neural network models. Users do not need to create additional `.py` files for the basic examples.

Start Jupyter from the project root directory:

```bash
jupyter notebook
```

Select the `Python (alphadp)` kernel, and run the notebooks according to the purpose of the experiment.

### Example notebooks

| Notebook | Purpose | Main output |
|---|---|---|
| `1_example_train_SAC.ipynb` | Train a SAC controller using the default environment, reward, and success settings. | Trained SAC model, best model, checkpoints, and training logs. |
| `2_example_eval_SAC.ipynb` | Load the trained SAC model and evaluate it on a fixed single-target DP case. | Evaluation metrics and trajectory/response plots. |
| `3_example_custom_reward.ipynb` | Demonstrate how to define and train with a user-defined reward function. | SAC model trained with a custom reward. |
| `4_example_custom_algorithm.ipynb` | Demonstrate how to register and train a custom algorithm class based on the SB3-style API. | Model trained through the custom algorithm interface. |
| `5_example_custom_model.ipynb` | Demonstrate how to use a custom feature extractor or neural network model. | Model trained with a customized policy representation. |

### Recommended order

For a basic training and evaluation workflow, run:

```text
1_example_train_SAC.ipynb
2_example_eval_SAC.ipynb
```

The first notebook trains a SAC-based DP controller and saves the results to:

```text
./results_default_sac/
├── best_model/
├── checkpoints/
├── eval_log/
└── training_log.csv
```

The best evaluation model is saved as:

```text
./results_default_sac/best_model/best_model.zip
```

The second notebook loads this best model and evaluates it on a deterministic single-target DP task. The initial vessel state and target state are defined directly in the notebook, and the evaluation script records the vessel trajectory, tracking errors, velocities, thruster responses, energy cost, and related diagnostic quantities.

### Extension examples

To test AlphaDP's extension interfaces, run the following notebooks independently:

```text
3_example_custom_reward.ipynb
4_example_custom_algorithm.ipynb
5_example_custom_model.ipynb
```

These notebooks show how to modify the reward function, register a custom algorithm, and introduce a customized neural network representation while reusing the same AlphaDP training pipeline. For formal experiments, users can increase `total_timesteps`, adjust evaluation frequency, and modify the environment or reward settings directly inside the notebooks.

## Configuration

AlphaDP uses four default yaml files:

- `default_env.yaml`: environment time step, episode length, target range, initial state range, vessel parameters, thruster parameters, current, wind, and wave settings.
- `default_reward.yaml`: reward terms, reward weights, bonus terms, and energy weights.
- `default_success.yaml`: position threshold, heading threshold, speed threshold, hold steps, and success bonus.
- `default_training.yaml`: algorithm name, number of environments, total timesteps, learning rate, batch size, network architecture, and logging settings.

You can modify these yaml files directly or overwrite parameters in Python:

```python
config = load_default_config()
config["task"]["random_target"] = False
config["task"]["eval_eta_ref"] = [5.0, 5.0, 30.0]
config["training"]["algorithm"] = "TD3"
```

## Built-in algorithms

The following algorithms are supported:

| Algorithm | Package | Typical use |
|---|---|---|
| SAC | Stable-Baselines3 | default off-policy continuous control |
| TD3 | Stable-Baselines3 | deterministic actor-critic control with action noise |
| DDPG | Stable-Baselines3 | deterministic actor-critic baseline |
| TQC | sb3-contrib | distributional off-policy continuous control |

Example:

```python
config = load_default_config()
config["training"]["algorithm"] = "TQC"
model, save_dir = train_drl(config=config)
```

## Custom reward interface

A custom reward object should provide a `compute(data)` method. The recommended usage is to define a factory function so that each parallel environment receives an independent reward object.

```python
class MyReward:
    def compute(self, data):
        pos_err = data["pos_err"]
        yaw_err = data["yaw_err_deg"]
        energy = data["energy_cost"]
        return -5.0 * pos_err -0.1 * abs(yaw_err) -0.01 * energy


def make_my_reward():
    return MyReward()

config = load_default_config()
config["custom_reward_factory"] = make_my_reward
model, save_dir = train_drl(config=config)
```

## Custom algorithm interface

A custom algorithm can be registered by passing a custom algorithm class:

```python
from stable_baselines3 import SAC

class ImprovedSAC(SAC):
    def __init__(self, *args, ent_coef="auto", target_update_interval=1, **kwargs):
        super().__init__(
            *args,
            ent_coef=ent_coef,
            target_update_interval=target_update_interval,
            **kwargs,
        )

config = load_default_config()
config["custom_algorithm_class"] = ImprovedSAC
config["training"].update({
    "algorithm": "CUSTOM_SAC",
    "custom_algorithm_base": "SAC",
    "custom_algorithm_kwargs": {
        "target_update_interval": 1,
    },
})

model, save_dir = train_drl(config=config)
```

## Custom neural network interface

A custom feature extractor can be registered through `custom_features_extractor_class`:

```python
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class DPFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        obs_dim = int(np.prod(observation_space.shape))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        observations = torch.flatten(observations, start_dim=1)
        return self.net(observations)

config = load_default_config()
config["custom_features_extractor_class"] = DPFeatureExtractor
config["custom_features_extractor_kwargs"] = {"features_dim": 128}
config["training"]["algorithm"] = "SAC"

model, save_dir = train_drl(config=config)
```

## Outputs

During training, AlphaDP saves:

- `training_log.csv`: episode-level training information.
- `best_model/best_model.zip`: best model selected by evaluation callback.
- `checkpoints/`: intermediate checkpoints.
- `eval_log/`: evaluation callback logs.
- `*_final.zip`: final model after the full training process.

## Notes

- The default short examples are intended for interface testing. For formal experiments, increase `total_timesteps` and evaluation frequency according to the task difficulty.
- TD3 and DDPG usually require exploration noise. The helper functions `train_td3()` and `train_ddpg()` enable action noise by default.
- When using parallel environments, custom reward functions should be passed through `custom_reward_factory` rather than a single shared reward instance.
- For reproducible comparison, keep the same random seed, environment configuration, and evaluation target across algorithms.

## Citation

If you use AlphaDP in academic work, please cite the corresponding software paper or project description once available.

## License

MIT License

Copyright (c) 2026 AlphaDP contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
