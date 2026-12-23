"""TD3 (Twin Delayed Deep Deterministic Policy Gradient) agent for AlphaDP."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alphadp.algorithms.backbones import backbone_spec_to_config
from alphadp.algorithms.base import BaseDPAlgorithm
from alphadp.algorithms.networks import DeterministicActor, TwinQNetwork, soft_update
from alphadp.algorithms.replay_buffer import ReplayBuffer


class TD3Agent(BaseDPAlgorithm):
    """Off-policy TD3 with twin critics, target policy smoothing, and delayed actor updates."""

    algo_name = "TD3"
    is_on_policy = False

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        actor_lr: float = 3e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        batch_size: int = 256,
        buffer_size: int = 200_000,
        learning_starts: int = 2_000,
        exploration_noise_init: float = 0.25,
        exploration_noise_end: float = 0.05,
        lr_end_frac: float = 0.15,
        rew_scale: float = 1.0,
        max_grad_norm: float = 1.0,
        backbone: Any = None,
        actor_backbone: Any = None,
        critic_backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ):
        super().__init__(obs_dim, act_dim, device)
        self.hidden_dim = int(hidden_dim)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.lr_end_frac = float(lr_end_frac)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.policy_noise = float(policy_noise)
        self.noise_clip = float(noise_clip)
        self.policy_delay = int(policy_delay)
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.learning_starts = int(learning_starts)
        self.exploration_noise_init = float(exploration_noise_init)
        self.exploration_noise_end = float(exploration_noise_end)
        self.exploration_noise = self.exploration_noise_init
        self.rew_scale = float(rew_scale)
        self.max_grad_norm = float(max_grad_norm)
        self._actor_bb_spec = backbone if actor_backbone is None else actor_backbone
        self._critic_bb_spec = backbone if critic_backbone is None else critic_backbone
        self._backbone_kwargs = dict(backbone_kwargs) if backbone_kwargs is not None else None

        self.actor = DeterministicActor(
            obs_dim, act_dim, hidden_dim, backbone=self._actor_bb_spec, backbone_kwargs=self._backbone_kwargs
        ).to(self.device)
        self.actor_target = copy.deepcopy(self.actor).to(self.device)
        self.critic = TwinQNetwork(
            obs_dim, act_dim, hidden_dim, backbone=self._critic_bb_spec, backbone_kwargs=self._backbone_kwargs
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.critic_lr)
        self._update_count = 0
        self._rng = np.random.default_rng(0)

    def set_progress(self, frac: float) -> None:
        f = float(np.clip(frac, 0.0, 1.0))
        self.exploration_noise = self.exploration_noise_init + f * (
            self.exploration_noise_end - self.exploration_noise_init
        )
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
        act = self.actor(obs_t).cpu().numpy().astype(np.float32)
        if not deterministic:
            noise = self._rng.normal(0.0, self.exploration_noise, size=act.shape).astype(np.float32)
            act = np.clip(act + noise, -1.0, 1.0)
        return act[0] if single else act

    def update(self, buffer: ReplayBuffer) -> dict[str, float]:
        self._update_count += 1
        obs, act, rew, next_obs, term = buffer.sample(self.batch_size, self.device)
        rew = rew * self.rew_scale

        with torch.no_grad():
            noise = (torch.randn_like(act) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_act = (self.actor_target(next_obs) + noise).clamp(-1.0, 1.0)
            tq1, tq2 = self.critic_target(next_obs, next_act)
            target_q = rew + self.gamma * (1.0 - term) * torch.min(tq1, tq2)

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_opt.step()

        actor_loss_val = float("nan")
        if self._update_count % self.policy_delay == 0:
            actor_loss = -self.critic.q1(obs, self.actor(obs)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.actor_opt.step()
            soft_update(self.critic_target, self.critic, self.tau)
            soft_update(self.actor_target, self.actor, self.tau)
            actor_loss_val = float(actor_loss.item())

        return {"actor_loss": actor_loss_val, "critic_loss": float(critic_loss.item())}

    def set_eval_mode(self) -> None:
        self.actor.eval()
        self.critic.eval()

    def set_train_mode(self) -> None:
        self.actor.train()
        self.critic.train()

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "hidden_dim": self.hidden_dim,
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "gamma": self.gamma,
            "tau": self.tau,
            "policy_noise": self.policy_noise,
            "noise_clip": self.noise_clip,
            "policy_delay": self.policy_delay,
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "exploration_noise_init": self.exploration_noise_init,
            "exploration_noise_end": self.exploration_noise_end,
            "lr_end_frac": self.lr_end_frac,
            "rew_scale": self.rew_scale,
            "max_grad_norm": self.max_grad_norm,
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
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.actor_target.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic"])
