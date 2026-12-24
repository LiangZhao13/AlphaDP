"""PPO (Proximal Policy Optimization) agent for AlphaDP."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from alphadp.algorithms.backbones import backbone_spec_to_config
from alphadp.algorithms.base import BaseDPAlgorithm
from alphadp.algorithms.networks import PPOActorCritic


class PPOAgent(BaseDPAlgorithm):
    """Vectorized PPO with separate actor/critic optimizers and GAE truncation bootstrap."""

    algo_name = "PPO"
    is_on_policy = True

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        actor_lr_init: float = 3e-4,
        actor_lr_end: float = 3e-5,
        critic_lr_init: float = 1e-3,
        critic_lr_end: float = 1e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.002,
        max_grad_norm: float = 0.5,
        target_kl: float | None = 0.05,
        update_epochs: int = 8,
        minibatch_size: int = 256,
        rew_scale: float = 0.05,
        backbone: Any = None,
        actor_backbone: Any = None,
        critic_backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
    ):
        super().__init__(obs_dim, act_dim, device)
        self.hidden_dim = int(hidden_dim)
        self.actor_lr_init = float(actor_lr_init)
        self.actor_lr_end = float(actor_lr_end)
        self.critic_lr_init = float(critic_lr_init)
        self.critic_lr_end = float(critic_lr_end)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_coef = float(clip_coef)
        self.ent_coef = float(ent_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.target_kl = target_kl
        self.update_epochs = int(update_epochs)
        self.minibatch_size = int(minibatch_size)
        if self.minibatch_size < 2:
            raise ValueError(f"minibatch_size must be >= 2, got {self.minibatch_size}.")
        self.rew_scale = float(rew_scale)
        self._actor_bb_spec = backbone if actor_backbone is None else actor_backbone
        self._critic_bb_spec = backbone if critic_backbone is None else critic_backbone
        self._backbone_kwargs = dict(backbone_kwargs) if backbone_kwargs is not None else None

        self.model = PPOActorCritic(
            obs_dim,
            act_dim,
            hidden_dim,
            actor_backbone=self._actor_bb_spec,
            critic_backbone=self._critic_bb_spec,
            backbone_kwargs=self._backbone_kwargs,
        ).to(self.device)
        self.actor_params = list(self.model.actor_mean.parameters()) + [self.model.actor_logstd]
        self.critic_params = list(self.model.critic.parameters())
        self.actor_opt = torch.optim.Adam(self.actor_params, lr=self.actor_lr_init, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=self.critic_lr_init, eps=1e-5)

    def set_lr_fraction(self, frac: float) -> tuple[float, float]:
        f = float(np.clip(frac, 0.0, 1.0))
        a_lr = self.actor_lr_init + f * (self.actor_lr_end - self.actor_lr_init)
        c_lr = self.critic_lr_init + f * (self.critic_lr_end - self.critic_lr_init)
        for pg in self.actor_opt.param_groups:
            pg["lr"] = a_lr
        for pg in self.critic_opt.param_groups:
            pg["lr"] = c_lr
        return a_lr, c_lr

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        single = obs.ndim == 1
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if single:
            obs_t = obs_t.unsqueeze(0)
        if deterministic:
            act = self.model.get_deterministic_action(obs_t)
        else:
            act, _, _, _ = self.model.get_action_and_value(obs_t)
        act_np = act.cpu().numpy().astype(np.float32)
        return act_np[0] if single else act_np

    @torch.no_grad()
    def get_action_and_value(self, obs_t: torch.Tensor):
        return self.model.get_action_and_value(obs_t)

    @torch.no_grad()
    def get_value(self, obs_t: torch.Tensor) -> torch.Tensor:
        return self.model.get_value(obs_t)

    def update(
        self,
        b_obs: torch.Tensor,
        b_act: torch.Tensor,
        b_logp: torch.Tensor,
        b_adv: torch.Tensor,
        b_ret: torch.Tensor,
    ) -> dict[str, float]:
        batch_size = b_obs.shape[0]
        if batch_size < 2:
            raise ValueError(f"PPO update requires batch_size >= 2, got {batch_size}.")
        mb_size = min(self.minibatch_size, batch_size)
        min_remainder = min(16, mb_size)
        b_inds = np.arange(batch_size)

        self.model.train()
        last_pg = 0.0
        last_vf = 0.0
        last_kl = 0.0
        n_updates = 0

        for _ in range(self.update_epochs):
            np.random.shuffle(b_inds)
            stop_early = False
            for start in range(0, batch_size, mb_size):
                mb_inds = b_inds[start : start + mb_size]
                if start > 0 and len(mb_inds) < min_remainder:
                    continue

                _, newlogprob, entropy, newvalue = self.model.get_action_and_value(
                    b_obs[mb_inds], b_act[mb_inds]
                )
                logratio = newlogprob - b_logp[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean().item()

                mb_adv = b_adv[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                actor_loss = pg_loss - self.ent_coef * entropy.mean()
                v_loss = 0.5 * ((newvalue - b_ret[mb_inds]) ** 2).mean()

                self.actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm)
                self.actor_opt.step()

                self.critic_opt.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm)
                self.critic_opt.step()

                last_pg = float(pg_loss.item())
                last_vf = float(v_loss.item())
                last_kl = float(approx_kl)
                n_updates += 1

                if self.target_kl is not None and approx_kl > self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        return {
            "actor_loss": last_pg,
            "critic_loss": last_vf,
            "approx_kl": last_kl,
            "n_updates": float(n_updates),
        }

    def set_eval_mode(self) -> None:
        self.model.eval()

    def set_train_mode(self) -> None:
        self.model.train()

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "hidden_dim": self.hidden_dim,
            "actor_lr_init": self.actor_lr_init,
            "actor_lr_end": self.actor_lr_end,
            "critic_lr_init": self.critic_lr_init,
            "critic_lr_end": self.critic_lr_end,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_coef": self.clip_coef,
            "ent_coef": self.ent_coef,
            "max_grad_norm": self.max_grad_norm,
            "target_kl": self.target_kl,
            "update_epochs": self.update_epochs,
            "minibatch_size": self.minibatch_size,
            "rew_scale": self.rew_scale,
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
        return {"model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()}}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
