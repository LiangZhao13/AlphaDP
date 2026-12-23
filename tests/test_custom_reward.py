"""Unit and integration tests for AlphaDP custom reward design interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import alphadp
from alphadp.envs.reward import compute_dp_reward


def _sample_scalar_args():
    eta = np.array([1.2, -0.5, np.deg2rad(12.0)])
    eta_prev = np.array([1.5, -0.8, np.deg2rad(15.0)])
    eta_ref = np.array([0.0, 0.0, 0.0])
    nu = np.array([0.25, -0.1, 0.02])
    action = np.array([0.2, -0.1, 0.15, -0.05, 0.3, 0.25])
    prev_action = np.array([0.1, 0.0, 0.05, -0.05, 0.2, 0.15])
    n_max = np.array([250.0, 250.0, 250.0, 250.0, 160.0, 160.0])
    n_prop = action * n_max
    tau_thr = np.array([12000.0, -5000.0, 200000.0])
    return eta, eta_prev, eta_ref, nu, action, prev_action, n_prop, n_max, tau_thr


def test_reward_builder_default_matches_compute_dp_reward():
    eta, eta_prev, eta_ref, nu, act, prev_act, n_prop, n_max, tau = _sample_scalar_args()
    ctx = alphadp.RewardContext.from_step(eta, eta_prev, eta_ref, nu, act, prev_act, n_prop, n_max, tau)
    rb = alphadp.RewardBuilder.default()

    d_prev = float(np.linalg.norm(eta_ref[:2] - eta_prev[:2]))
    d_curr = float(np.linalg.norm(eta_ref[:2] - eta[:2]))
    t_prev = float(abs(alphadp.physics.math_utils.ssa(eta_ref[2] - eta_prev[2])))
    t_curr = float(abs(alphadp.physics.math_utils.ssa(eta_ref[2] - eta[2])))
    ref_val = float(compute_dp_reward(d_prev, t_prev, d_curr, t_curr, nu, act, prev_act))

    assert abs(float(rb(ctx)) - ref_val) < 1e-12


def test_all_builtin_terms_scalar_and_batched():
    terms = alphadp.list_reward_terms()
    assert len(terms) == 16
    names = [t["name"] for t in terms]

    eta, eta_prev, eta_ref, nu, act, prev_act, n_prop, n_max, tau = _sample_scalar_args()
    ctx_s = alphadp.RewardContext.from_step(eta, eta_prev, eta_ref, nu, act, prev_act, n_prop, n_max, tau)
    ctx_b = alphadp.RewardContext.from_step(
        np.tile(eta, (4, 1)),
        np.tile(eta_prev, (4, 1)),
        np.tile(eta_ref, (4, 1)),
        np.tile(nu, (4, 1)),
        np.tile(act, (4, 1)),
        np.tile(prev_act, (4, 1)),
        np.tile(n_prop, (4, 1)),
        n_max,
        np.tile(tau, (4, 1)),
    )

    rb = alphadp.RewardBuilder(terms={name: 1.0 for name in names}, name="all_terms")
    bd_s = rb.breakdown(ctx_s)
    bd_b = rb.breakdown(ctx_b)
    assert np.isfinite(bd_s["total"])
    assert bd_b["total"].shape == (4,)
    assert np.all(np.isfinite(bd_b["total"]))
    assert np.allclose(bd_b["total"], bd_s["total"])

    # Round-trip JSON serialization
    restored = alphadp.RewardBuilder.from_dict(rb.to_dict())
    assert restored.term_names == rb.term_names
    assert abs(float(restored(ctx_s)) - float(rb(ctx_s))) < 1e-12


def test_reward_builder_fluent_api_and_custom_term():
    rb = alphadp.RewardBuilder(terms={"pos_error": 0.2, "energy": 0.05}, name="test")
    rb.set_weight("pos_error", 0.5).remove("energy").add("smoothness", weight=0.1)
    assert rb.is_serializable
    assert rb.term_names == ["pos_error", "smoothness"]
    assert "pos_error" in rb.summary()

    rb.add_custom("speed_cap", fn=lambda ctx: -np.maximum(ctx.v_lin - 0.1, 0.0) ** 2, weight=1.0)
    assert not rb.is_serializable
    with pytest.raises(ValueError):
        rb.to_dict()


def test_train_and_eval_with_reward_builder_and_callable(tmp_path: Path):
    cfg = alphadp.EnvConfig(
        disturbance=alphadp.DisturbanceConfig.moderate(),
        ekf=alphadp.EKFConfig(enabled=True),
    )
    rb = alphadp.RewardBuilder(
        terms={
            "pos_error": 0.2,
            "yaw_error": 0.8,
            "pos_progress": 0.8,
            "power_cubic": 0.05,
            "smoothness": 0.05,
        },
        name="custom_energy",
    )

    out1 = tmp_path / "rb_ppo"
    res1 = alphadp.train(
        algo="PPO",
        env_config=cfg,
        reward_fn=rb,
        total_steps=2048,
        num_envs=8,
        rollout_steps=64,
        eval_every_steps=1024,
        save_dir=out1,
        verbose=False,
    )
    assert res1.best_model_path.exists()

    # Evaluate checkpoint without passing reward_fn: should auto-restore reward_spec
    ev1 = alphadp.evaluate(res1.best_model_path, mode="point_to_point", segment_time=5.0, save_plots=False, verbose=False)
    ev1_explicit = alphadp.evaluate(
        res1.best_model_path, mode="point_to_point", segment_time=5.0, reward_fn=rb, save_plots=False, verbose=False
    )
    assert abs(ev1.metrics["eval_reward"] - ev1_explicit.metrics["eval_reward"]) < 1e-12

    # Standalone callable reward function
    def my_fn(ctx):
        return -0.3 * ctx.pos_err - 0.5 * ctx.yaw_err - 0.05 * np.mean(ctx.action ** 2, axis=-1)

    out2 = tmp_path / "fn_sac"
    res2 = alphadp.train(
        algo="SAC",
        env_config=cfg,
        reward_fn=my_fn,
        total_steps=512,
        num_envs=4,
        eval_every_steps=256,
        algo_kwargs={"learning_starts": 128, "batch_size": 64, "buffer_size": 5000},
        save_dir=out2,
        verbose=False,
    )
    assert res2.best_model_path.exists()
    ev2 = alphadp.evaluate(
        res2.best_model_path, mode="point_to_point", segment_time=5.0, reward_fn=my_fn, save_plots=False, verbose=False
    )
    assert np.isfinite(ev2.metrics["eval_reward"])
