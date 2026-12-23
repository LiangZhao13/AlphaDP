"""Universal adapter wrapping custom policies for seamless `alphadp.evaluate(...)`."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from alphadp.algorithms.base import BaseDPAlgorithm, resolve_device


class PolicyAdapter(BaseDPAlgorithm):
    """Wraps any user policy object so it conforms to `BaseDPAlgorithm`.

    Supported policy formats:
      - `BaseDPAlgorithm` (returned directly by `wrap_policy`)
      - Any object with `.select_action(obs, deterministic=True)`
      - Stable-Baselines3 style objects with `.predict(obs, deterministic=True)`
      - PyTorch `nn.Module` mapping `(B, obs_dim)` float tensor -> `(B, act_dim)` tensor
      - Plain Python callable `fn(obs) -> np.ndarray`
    """

    algo_name = "CUSTOM"
    is_on_policy = False

    def __init__(
        self,
        policy: Any,
        name: str | None = None,
        obs_dim: int = 23,
        act_dim: int = 4,
        device: str | torch.device | None = None,
    ):
        super().__init__(obs_dim=obs_dim, act_dim=act_dim, device=device)
        self.policy = policy
        if name is not None:
            self.algo_name = str(name)
        elif hasattr(policy, "algo_name"):
            self.algo_name = str(policy.algo_name)
        elif isinstance(policy, nn.Module):
            self.algo_name = policy.__class__.__name__
        elif hasattr(policy, "__name__"):
            self.algo_name = str(policy.__name__)
        else:
            self.algo_name = policy.__class__.__name__

    def _infer_torch_device(self) -> torch.device:
        if isinstance(self.policy, nn.Module):
            params = list(self.policy.parameters())
            if params:
                return params[0].device
        return self.device

    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        obs_arr = np.asarray(obs, dtype=np.float32)

        if hasattr(self.policy, "select_action") and callable(self.policy.select_action):
            act = self.policy.select_action(obs_arr, deterministic=deterministic)
        elif hasattr(self.policy, "predict") and callable(self.policy.predict):
            pred = self.policy.predict(obs_arr, deterministic=deterministic)
            act = pred[0] if isinstance(pred, tuple) else pred
        elif isinstance(self.policy, nn.Module):
            dev = self._infer_torch_device()
            single = obs_arr.ndim == 1
            obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=dev)
            if single:
                obs_t = obs_t.unsqueeze(0)
            with torch.no_grad():
                out = self.policy(obs_t)
                if isinstance(out, tuple):
                    out = out[0]
            act = out.detach().cpu().numpy()
            if single:
                act = act[0]
        elif callable(self.policy):
            act = self.policy(obs_arr)
        else:
            raise TypeError(
                f"Cannot adapt policy of type {type(self.policy).__name__}. "
                "Provide a BaseDPAlgorithm, torch.nn.Module, SB3-style .predict() model, "
                ".select_action() object, or callable fn(obs)."
            )

        return np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)

    def get_config(self) -> dict[str, Any]:
        return {"name": self.algo_name, "type": type(self.policy).__name__}

    def get_state_dict(self) -> dict[str, Any]:
        if isinstance(self.policy, nn.Module):
            return {"policy": {k: v.detach().cpu() for k, v in self.policy.state_dict().items()}}
        raise NotImplementedError("PolicyAdapter only supports state_dict for torch.nn.Module policies.")

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if isinstance(self.policy, nn.Module) and "policy" in state:
            self.policy.load_state_dict(state["policy"])
            return
        raise NotImplementedError("PolicyAdapter only supports load_state_dict for torch.nn.Module policies.")

    def set_eval_mode(self) -> None:
        if isinstance(self.policy, nn.Module):
            self.policy.eval()

    def set_train_mode(self) -> None:
        if isinstance(self.policy, nn.Module):
            self.policy.train()


def wrap_policy(
    policy: Any,
    name: str | None = None,
    device: str | torch.device | None = None,
) -> BaseDPAlgorithm:
    """Return `policy` as a `BaseDPAlgorithm` (wrapping via `PolicyAdapter` if needed)."""
    if isinstance(policy, BaseDPAlgorithm):
        return policy
    return PolicyAdapter(policy=policy, name=name, device=resolve_device(device))
