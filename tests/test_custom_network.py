"""Tests for pluggable custom neural network backbones across AlphaDP algorithms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import alphadp
from alphadp.algorithms.backbones import BACKBONES


class _TinyGatedNet(alphadp.BaseBackbone):
    """Minimal registered custom backbone for round-trip tests."""

    def __init__(self, in_dim: int, out_dim: int = 64):
        super().__init__(in_dim, out_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.gate = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.proj(x)) * torch.sigmoid(self.gate(x))


class _RawCustomModule(nn.Module):
    """Unregistered plain nn.Module without BaseBackbone inheritance."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@pytest.mark.parametrize("backbone_name", ["mlp", "residual", "se_mlp", "attention"])
@pytest.mark.parametrize("algo_name", ["PPO", "TD3", "SAC", "DDPG", "TQC"])
def test_builtin_backbones_all_algorithms(backbone_name: str, algo_name: str):
    obs_dim, act_dim = 24, 6
    agent = alphadp.create_agent(
        algo=algo_name,
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=64,
        backbone=backbone_name,
        device="cpu",
    )
    obs_single = np.zeros(obs_dim, dtype=np.float32)
    obs_batch = np.random.randn(4, obs_dim).astype(np.float32)

    a_single = agent.select_action(obs_single, deterministic=True)
    a_batch = agent.select_action(obs_batch, deterministic=False)

    assert a_single.shape == (act_dim,)
    assert a_batch.shape == (4, act_dim)
    assert np.all(np.isfinite(a_single))
    assert np.all(np.isfinite(a_batch))
    assert np.all(np.abs(a_single) <= 1.0 + 1e-6)


def test_list_backbones_and_register_round_trip(tmp_path: Path):
    for name in ("mlp", "residual", "se_mlp", "attention"):
        assert name in alphadp.list_backbones()

    key = "tiny_gated_test_bb"
    try:
        alphadp.register_backbone(key, _TinyGatedNet, overwrite=True)
        assert key in alphadp.list_backbones()

        res = alphadp.train(
            algo="PPO",
            total_steps=512,
            num_envs=4,
            rollout_steps=64,
            eval_every_steps=512,
            backbone=key,
            backbone_kwargs={"out_dim": 64},
            algo_kwargs={"hidden_dim": 64, "minibatch_size": 64, "update_epochs": 1},
            save_dir=tmp_path / "custom_bb_ppo",
            show_plot=False,
            verbose=False,
        )
        assert res.best_model_path.exists()

        loaded = alphadp.load_model(res.best_model_path, device="cpu")
        cfg = loaded.get_config()
        assert cfg["actor_backbone"] == key
        assert cfg["critic_backbone"] == key
        assert cfg["backbone_kwargs"] == {"out_dim": 64}

        eval_res = alphadp.evaluate(
            res.best_model_path,
            mode="point_to_point",
            target=[3.0, 2.0, 10.0],
            segment_time=2.0,
            disturbance="calm",
            save_dir=tmp_path / "eval_custom_bb",
            show_plots=False,
            verbose=False,
        )
        assert np.isfinite(eval_res.metrics["mean_pos_err_m"])
    finally:
        BACKBONES.pop(key, None)


def test_raw_unregistered_nn_module_backbone():
    agent = alphadp.create_agent(
        algo="SAC",
        obs_dim=24,
        act_dim=6,
        hidden_dim=64,
        backbone=_RawCustomModule,
        device="cpu",
    )
    act = agent.select_action(np.random.randn(5, 24).astype(np.float32), deterministic=True)
    assert act.shape == (5, 6)
    assert np.all(np.isfinite(act))


def test_default_checkpoint_compatibility(tmp_path: Path):
    # Verify backbone=None preserves original baseline layer names & loads existing checkpoints
    existing = Path("/home/antigravity/AlphaDP/runs/convergence_verify/ppo/best_model.pt")
    if existing.exists():
        loaded = alphadp.load_model(existing, device="cpu")
        act = loaded.select_action(np.zeros(24, dtype=np.float32), deterministic=True)
        assert act.shape == (6,)
        assert np.all(np.isfinite(act))
    else:
        agent = alphadp.create_agent("PPO", obs_dim=24, act_dim=6, device="cpu")
        ckpt = tmp_path / "default_ppo.pt"
        agent.save(ckpt)
        loaded = alphadp.load_model(ckpt, device="cpu")
        assert "actor_backbone" not in loaded.get_config()
