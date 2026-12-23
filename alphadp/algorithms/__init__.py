"""Algorithm registry, factory, and checkpoint loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from alphadp.algorithms.adapter import PolicyAdapter, wrap_policy
from alphadp.algorithms.backbones import (
    BACKBONES,
    BaseBackbone,
    MLPBackbone,
    ResidualMLPBackbone,
    SEAttentionBackbone,
    SelfAttentionBackbone,
    build_backbone,
    list_backbones,
    register_backbone,
)
from alphadp.algorithms.base import BaseDPAlgorithm, resolve_device
from alphadp.algorithms.ddpg import DDPGAgent
from alphadp.algorithms.ppo import PPOAgent
from alphadp.algorithms.replay_buffer import ReplayBuffer
from alphadp.algorithms.sac import SACAgent
from alphadp.algorithms.td3 import TD3Agent
from alphadp.algorithms.tqc import TQCAgent

ALGORITHMS: dict[str, type[BaseDPAlgorithm]] = {
    "PPO": PPOAgent,
    "TD3": TD3Agent,
    "SAC": SACAgent,
    "DDPG": DDPGAgent,
    "TQC": TQCAgent,
}


def list_algorithms() -> list[str]:
    """Return list of supported RL algorithm names."""
    return list(ALGORITHMS.keys())


def register_algorithm(
    name: str,
    cls: type[BaseDPAlgorithm] | None = None,
    overwrite: bool = False,
):
    """Register a custom `BaseDPAlgorithm` subclass (supports direct call or decorator).

    Examples:
        register_algorithm("MY_PPO", MyPPO)

        @register_algorithm("MY_PPO", overwrite=True)
        class MyPPO(PPOAgent):
            ...
    """
    key = name.strip().upper()
    if not key:
        raise ValueError("Algorithm name must be a non-empty string.")

    def _register(target_cls: type[BaseDPAlgorithm]) -> type[BaseDPAlgorithm]:
        if not (isinstance(target_cls, type) and issubclass(target_cls, BaseDPAlgorithm)):
            raise TypeError(
                f"Registered algorithm '{key}' must be a subclass of BaseDPAlgorithm, "
                f"got {target_cls!r}."
            )
        if key in ALGORITHMS and not overwrite:
            raise ValueError(
                f"Algorithm '{key}' is already registered. Pass overwrite=True to replace it."
            )
        target_cls.algo_name = key
        ALGORITHMS[key] = target_cls
        return target_cls

    if cls is not None:
        return _register(cls)
    return _register


def create_agent(
    algo: str,
    obs_dim: int,
    act_dim: int,
    device: str | torch.device | None = None,
    **kwargs: Any,
) -> BaseDPAlgorithm:
    """Instantiate one of the built-in or registered algorithms by name."""
    key = algo.strip().upper()
    if key not in ALGORITHMS:
        raise ValueError(f"Unsupported algorithm '{algo}'. Choose from {list_algorithms()}.")
    return ALGORITHMS[key](obs_dim=obs_dim, act_dim=act_dim, device=device, **kwargs)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[BaseDPAlgorithm, dict[str, Any]]:
    """Load an AlphaDP checkpoint safely and return `(agent, metadata)`."""
    ckpt_path = Path(path)
    dev = resolve_device(device)
    payload = torch.load(ckpt_path, map_location=dev, weights_only=True)
    agent = create_agent(
        algo=payload["algo"],
        obs_dim=int(payload["obs_dim"]),
        act_dim=int(payload["act_dim"]),
        device=dev,
        **payload.get("algo_config", {}),
    )
    agent.load_state_dict(payload["state"])
    agent.set_eval_mode()
    return agent, payload.get("metadata", {})


def load_model(path: str | Path, device: str | torch.device | None = None) -> BaseDPAlgorithm:
    """Load a trained AlphaDP agent from checkpoint path."""
    agent, _ = load_checkpoint(path, device=device)
    return agent


__all__ = [
    "ALGORITHMS",
    "BACKBONES",
    "BaseBackbone",
    "MLPBackbone",
    "ResidualMLPBackbone",
    "SEAttentionBackbone",
    "SelfAttentionBackbone",
    "list_backbones",
    "register_backbone",
    "build_backbone",
    "BaseDPAlgorithm",
    "PolicyAdapter",
    "ReplayBuffer",
    "PPOAgent",
    "DDPGAgent",
    "TD3Agent",
    "SACAgent",
    "TQCAgent",
    "list_algorithms",
    "register_algorithm",
    "create_agent",
    "wrap_policy",
    "load_checkpoint",
    "load_model",
]
