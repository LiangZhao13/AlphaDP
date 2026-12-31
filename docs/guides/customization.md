# Customization (Rewards, Algorithms & Backbones)

AlphaDP is designed so researchers can swap **reward functions**, **DRL algorithms**, and **neural network backbones** with minimal boilerplate while keeping the vessel physics, reference model, observer, and evaluation harness unchanged.

---

## 1. Custom Reward Design (`RewardBuilder` & `RewardContext`)

Inspect all built-in selectable reward terms with `alphadp.list_reward_terms()` (`pos_lin`, `pos_exp`, `yaw_lin`, `yaw_exp`, `yaw_sq`, `pos_progress`, `yaw_progress`, `station_hold`, `vel_lin`, `vel_yaw`, `energy`, `power_cubic`, `smoothness`).

Each term already carries its physical sign (`penalty` returns negative values, `bonus` returns positive values), so weights are normally positive:

```python
import numpy as np
import alphadp

reward = (
    alphadp.RewardBuilder(termination_penalty=10.0, name="eco_dp")
    .add("pos_exp", weight=0.45, scale=1.0)
    .add("yaw_exp", weight=0.40, scale=0.15)
    .add("pos_progress", weight=0.80)
    .add("yaw_progress", weight=1.50)
    .add("station_hold", weight=0.80)
    .add("power_cubic", weight=0.06)
    .add("smoothness", weight=0.08)
)

# Pass directly to train() and evaluate()
result = alphadp.train(algo="PPO", reward_fn=reward, total_steps=245_760, save_dir="runs/eco_ppo")
```

You can also pass any pure Python callable `fn(ctx: RewardContext) -> np.ndarray | float` that works seamlessly on both scalar evaluation steps and batched `(N,)` training steps. See `examples/1_Custom_Reward_Design.ipynb` for a complete worked example.

---

## 2. Custom DRL Algorithms & Gymnasium Interface

### Standard Gymnasium API (`AlphaDP-v0`)

Importing `alphadp` automatically registers `"AlphaDP-v0"` with Gymnasium:

```python
import gymnasium as gym
import alphadp

env = gym.make("AlphaDP-v0")
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

# High-throughput vectorized environment
vec_env = alphadp.make_vec_env(num_envs=16, seed=42)
```

### Registering a Custom Algorithm (`@register_algorithm`)

Subclass `BaseDPAlgorithm` (or any built-in agent such as `PPOAgent`) and register it to use directly inside `alphadp.train(...)`:

```python
import alphadp

@alphadp.register_algorithm("MY_PPO", overwrite=True)
class MyPPO(alphadp.PPOAgent):
    pass

res = alphadp.train(algo="MY_PPO", total_steps=122_880, save_dir="runs/my_ppo")
```

For external or standalone policy functions (e.g., custom A2C loops, SB3 policies, or heuristic baselines), wrap them with `alphadp.wrap_policy(fn)` so they work directly with `alphadp.evaluate(...)`. See `examples/2_Custom_DRL_Algorithm.ipynb`.

---

## 3. Custom Neural Network Backbones (`@register_backbone`)

All built-in agents accept a pluggable feature-extractor backbone mapping `(B, obs_dim) -> (B, out_dim)`:

- Built-in backbones: `"mlp"`, `"residual"`, `"se_mlp"`, `"attention"` (`alphadp.list_backbones()`).
- Custom backbones: subclass `BaseBackbone` and decorate with `@register_backbone("name")`.

```python
import torch
import torch.nn as nn
import alphadp

@alphadp.register_backbone("gated_mlp", overwrite=True)
class GatedMLPBackbone(alphadp.BaseBackbone):
    def __init__(self, in_dim: int, out_dim: int = 256):
        super().__init__(in_dim, out_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.gate = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(x)) * torch.sigmoid(self.gate(x))

result = alphadp.train(
    algo="PPO",
    backbone="gated_mlp",
    total_steps=245_760,
    save_dir="runs/ppo_gated",
)
```

See `examples/3_Custom_Neural_Network.ipynb` for a 23-dim (7 physical token groups) Multi-Head Feature-Group Attention + Gating backbone (`dp_attention`).
