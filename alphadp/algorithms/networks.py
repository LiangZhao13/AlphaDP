"""Neural network architectures shared across PPO, DDPG, TD3, SAC, and TQC."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from alphadp.algorithms.backbones import build_backbone


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for t_param, s_param in zip(target.parameters(), source.parameters()):
            t_param.data.lerp_(s_param.data, tau)


class PPOActorCritic(nn.Module):
    """Orthogonal-initialized Actor-Critic with optional pluggable backbones.

    When `actor_backbone` / `critic_backbone` are omitted, builds the exact
    baseline Tanh MLP so all existing checkpoints load unchanged.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        actor_backbone: Any = None,
        critic_backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        if actor_backbone is None:
            self.actor_mean = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
            )
        else:
            a_bb, a_feat = build_backbone(actor_backbone, obs_dim, default_out_dim=hidden_dim, kwargs=backbone_kwargs)
            self.actor_mean = nn.Sequential(
                a_bb,
                layer_init(nn.Linear(a_feat, act_dim), std=0.01),
            )

        if critic_backbone is None:
            self.critic = nn.Sequential(
                layer_init(nn.Linear(obs_dim, hidden_dim)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_dim, 1), std=1.0),
            )
        else:
            c_bb, c_feat = build_backbone(critic_backbone, obs_dim, default_out_dim=hidden_dim, kwargs=backbone_kwargs)
            self.critic = nn.Sequential(
                c_bb,
                layer_init(nn.Linear(c_feat, 1), std=1.0),
            )

        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.3))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(obs)
        logstd = torch.clamp(self.actor_logstd, -2.5, 0.2).expand_as(mean)
        std = torch.exp(logstd)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value

    def get_deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor_mean(obs), -1.0, 1.0)


class DeterministicActor(nn.Module):
    """Tanh-bounded deterministic policy for DDPG and TD3 with optional backbone."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        if backbone is None:
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, act_dim),
                nn.Tanh(),
            )
            nn.init.uniform_(self.net[-2].weight, -3e-3, 3e-3)
            nn.init.uniform_(self.net[-2].bias, -3e-3, 3e-3)
        else:
            bb, feat_dim = build_backbone(backbone, obs_dim, default_out_dim=hidden_dim, kwargs=backbone_kwargs)
            head = nn.Linear(feat_dim, act_dim)
            nn.init.uniform_(head.weight, -3e-3, 3e-3)
            nn.init.uniform_(head.bias, -3e-3, 3e-3)
            self.net = nn.Sequential(bb, head, nn.Tanh())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian policy for SAC and TQC with optional backbone."""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        if backbone is None:
            self.backbone = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            feat_dim = hidden_dim
        else:
            self.backbone, feat_dim = build_backbone(
                backbone, obs_dim, default_out_dim=hidden_dim, kwargs=backbone_kwargs
            )
        self.mean_head = nn.Linear(feat_dim, act_dim)
        self.log_std_head = nn.Linear(feat_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        std = torch.exp(log_std)
        normal = Normal(mean, std)
        u = normal.rsample()
        action = torch.tanh(u)
        log_prob = normal.log_prob(u) - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return action, log_prob.sum(dim=-1)

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(obs)
        return torch.tanh(mean)


class QNetwork(nn.Module):
    """Single state-action Q-network with optional backbone."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        if backbone is None:
            self.net = nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            bb, feat_dim = build_backbone(
                backbone, obs_dim + act_dim, default_out_dim=hidden_dim, kwargs=backbone_kwargs
            )
            self.net = nn.Sequential(bb, nn.Linear(feat_dim, 1))

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1)).squeeze(-1)


class TwinQNetwork(nn.Module):
    """Clipped double-Q critic network for TD3 and SAC."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.q1 = QNetwork(obs_dim, act_dim, hidden_dim, backbone=backbone, backbone_kwargs=backbone_kwargs)
        self.q2 = QNetwork(obs_dim, act_dim, hidden_dim, backbone=backbone, backbone_kwargs=backbone_kwargs)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(obs, action), self.q2(obs, action)


class QuantileCriticEnsemble(nn.Module):
    """Ensemble of distributional quantile critics for TQC."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 256,
        n_critics: int = 2,
        n_quantiles: int = 25,
        backbone: Any = None,
        backbone_kwargs: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.n_critics = int(n_critics)
        self.n_quantiles = int(n_quantiles)
        critics = []
        for _ in range(self.n_critics):
            if backbone is None:
                critics.append(
                    nn.Sequential(
                        nn.Linear(obs_dim + act_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, n_quantiles),
                    )
                )
            else:
                bb, feat_dim = build_backbone(
                    backbone, obs_dim + act_dim, default_out_dim=hidden_dim, kwargs=backbone_kwargs
                )
                critics.append(nn.Sequential(bb, nn.Linear(feat_dim, n_quantiles)))
        self.critics = nn.ModuleList(critics)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return quantiles of shape (batch, n_critics, n_quantiles)."""
        x = torch.cat([obs, action], dim=-1)
        return torch.stack([net(x) for net in self.critics], dim=1)


def quantile_huber_loss(
    current_quantiles: torch.Tensor,
    target_quantiles: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """Pairwise quantile Huber loss (Kuznetsov et al., 2020 TQC)."""
    n_quantiles = current_quantiles.shape[-1]
    cum_prob = (
        torch.arange(n_quantiles, device=current_quantiles.device, dtype=torch.float32) + 0.5
    ) / n_quantiles
    cum_prob = cum_prob.view(1, 1, n_quantiles, 1)

    pairwise_delta = target_quantiles.unsqueeze(1).unsqueeze(2) - current_quantiles.unsqueeze(-1)
    abs_delta = pairwise_delta.abs()
    huber = torch.where(
        abs_delta <= kappa,
        0.5 * pairwise_delta * pairwise_delta,
        kappa * (abs_delta - 0.5 * kappa),
    )
    weight = (cum_prob - (pairwise_delta.detach() < 0.0).float()).abs()
    return (weight * huber).mean()
