"""TQC (Truncated Quantile Critics) agent for AlphaDP."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from alphadp.algorithms.backbones import backbone_spec_to_config
from alphadp.algorithms.base import BaseDPAlgorithm
from alphadp.algorithms.networks import (
    QuantileCriticEnsemble,
    SquashedGaussianActor,
    quantile_huber_loss,
    soft_update,
)
from alphadp.algorithms.replay_buffer import ReplayBuffer


class TQCAgent(BaseDPAlgorithm):
    """Distributional off-policy TQC (Kuznetsov et al., 2020) with truncated target quantiles."""

    algo_name = "TQC"
    is_on_policy = False

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        n_critics: int = 2,
        n_quantiles: int = 25,
        top_quantiles_to_drop_per_net: int = 2,
        actor_lr: float = 3e-4,
        critic_lr: float = 1e-3,
        alpha_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        batch_size: int = 256,
        buffer_size: int = 200_000,
        learning_starts: int = 2_000,
        rew_scale: float = 1.0,
        max_grad_norm: float = 1.0,
        init_alpha: float = 0.1,
        target_entropy: float | None = None,
        lr_end_frac: float = 0.15,
        backbone: Any = None,
        actor_backbone: Any = None,
        critic_backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ):
        super().__init__(obs_dim, act_dim, device)
        self.hidden_dim = int(hidden_dim)
        self.n_critics = int(n_critics)
        self.n_quantiles = int(n_quantiles)
        self.top_quantiles_to_drop_per_net = int(top_quantiles_to_drop_per_net)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.lr_end_frac = float(lr_end_frac)
        self.alpha_lr = float(alpha_lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.learning_starts = int(learning_starts)
        self.rew_scale = float(rew_scale)
        self.max_grad_norm = float(max_grad_norm)
        self.init_alpha = float(init_alpha)
        self.target_entropy = float(-act_dim if target_entropy is None else target_entropy)
        self._actor_bb_spec = backbone if actor_backbone is None else actor_backbone
        self._critic_bb_spec = backbone if critic_backbone is None else critic_backbone
        self._backbone_kwargs = dict(backbone_kwargs) if backbone_kwargs is not None else None

        total_quantiles = self.n_critics * self.n_quantiles
        self._n_target_quantiles = max(
            1, total_quantiles - self.n_critics * self.top_quantiles_to_drop_per_net
        )

        self.actor = SquashedGaussianActor(
            obs_dim, act_dim, hidden_dim, backbone=self._actor_bb_spec, backbone_kwargs=self._backbone_kwargs
        ).to(self.device)
        self.critic = QuantileCriticEnsemble(
            obs_dim,
            act_dim,
            hidden_dim,
            n_critics=self.n_critics,
            n_quantiles=self.n_quantiles,
            backbone=self._critic_bb_spec,
            backbone_kwargs=self._backbone_kwargs,
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.log_alpha = torch.tensor(
            np.log(max(self.init_alpha, 1e-4)), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp(1e-4, 5.0)

    def set_progress(self, frac: float) -> None:
        f = float(np.clip(frac, 0.0, 1.0))
        lr_mult = 1.0 + f * (self.lr_end_frac - 1.0)
        for pg in self.actor_opt.param_groups:
            pg["lr"] = self.actor_lr * lr_mult
        for pg in self.critic_opt.param_groups:
            pg["lr"] = self.critic_lr * lr_mult

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        single = obs.ndim == 1
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if single:
            obs_t = obs_t.unsqueeze(0)
        if deterministic:
            act = self.actor.deterministic(obs_t)
        else:
            act, _ = self.actor.sample(obs_t)
        act_np = act.cpu().numpy().astype(np.float32)
        return act_np[0] if single else act_np

    def update(self, buffer: ReplayBuffer) -> dict[str, float]:
        obs, act, rew, next_obs, term = buffer.sample(self.batch_size, self.device)
        rew = rew * self.rew_scale
        alpha = self.alpha.detach()

        with torch.no_grad():
            next_act, next_logp = self.actor.sample(next_obs)
            next_z = self.critic_target(next_obs, next_act).reshape(self.batch_size, -1)
            sorted_z, _ = torch.sort(next_z, dim=1)
            truncated_z = sorted_z[:, : self._n_target_quantiles]
            target_z = rew.unsqueeze(1) + self.gamma * (1.0 - term.unsqueeze(1)) * (
                truncated_z - alpha * next_logp.unsqueeze(1)
            )

        curr_z = self.critic(obs, act)
        critic_loss = quantile_huber_loss(curr_z, target_z)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_opt.step()

        new_act, logp = self.actor.sample(obs)
        q_pi = self.critic(obs, new_act).mean(dim=(1, 2))
        actor_loss = (alpha * logp - q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        soft_update(self.critic_target, self.critic, self.tau)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "alpha": float(self.alpha.item()),
        }

    def set_eval_mode(self) -> None:
        self.actor.eval()
        self.critic.eval()

    def set_train_mode(self) -> None:
        self.actor.train()
        self.critic.train()

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "hidden_dim": self.hidden_dim,
            "n_critics": self.n_critics,
            "n_quantiles": self.n_quantiles,
            "top_quantiles_to_drop_per_net": self.top_quantiles_to_drop_per_net,
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "alpha_lr": self.alpha_lr,
            "gamma": self.gamma,
            "tau": self.tau,
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "rew_scale": self.rew_scale,
            "max_grad_norm": self.max_grad_norm,
            "init_alpha": self.init_alpha,
            "target_entropy": self.target_entropy,
            "lr_end_frac": self.lr_end_frac,
        }
        a_bb = backbone_spec_to_config(self._actor_bb_spec)
        c_bb = backbone_spec_to_config(self._critic_bb_spec)
        if a_bb is not None:
            cfg["actor_backbone"] = a_bb
        if c_bb is not None:
            cfg["critic_backbone"] = c_bb
        if self._backbone_kwargs is not None:
            cfg["backbone_kwargs"] = dict(self._backbone_kwargs)
        return cfg

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "log_alpha": self.log_alpha.detach().cpu(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic"])
        if "log_alpha" in state:
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"].to(self.device))
