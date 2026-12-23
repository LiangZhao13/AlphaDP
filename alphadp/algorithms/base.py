"""Base interface for all AlphaDP reinforcement learning algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class BaseDPAlgorithm(ABC):
    """Common interface shared by PPO, DDPG, TD3, SAC, and TQC."""

    algo_name: str = "BASE"
    is_on_policy: bool = False

    def __init__(self, obs_dim: int, act_dim: int, device: str | torch.device | None = None):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = resolve_device(device)

    @abstractmethod
    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Return normalized thruster action in [-1, 1] for shape (obs_dim,) or (N, obs_dim)."""

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable algorithm hyperparameters."""

    @abstractmethod
    def get_state_dict(self) -> dict[str, Any]:
        """Return CPU-mapped state dict suitable for safe torch.save."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore weights from state dict."""

    @abstractmethod
    def set_eval_mode(self) -> None:
        """Switch networks to eval mode."""

    @abstractmethod
    def set_train_mode(self) -> None:
        """Switch networks to train mode."""

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save model checkpoint using only tensors and native Python primitives."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algo": self.algo_name,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "algo_config": self.get_config(),
            "state": self.get_state_dict(),
            "metadata": metadata if metadata is not None else {},
        }
        torch.save(payload, out_path)
        return out_path
