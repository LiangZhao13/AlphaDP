"""Unified on-policy / off-policy training loop with real-time checkpoint & log saving."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from alphadp.algorithms import BaseDPAlgorithm, create_agent
from alphadp.algorithms.ppo import PPOAgent
from alphadp.algorithms.replay_buffer import ReplayBuffer
from alphadp.config import DisturbanceConfig, EnvConfig
from alphadp.envs.reward import RewardBuilder, RewardContext
from alphadp.envs.vec_dp_env import VecDPEnv
from alphadp.evaluation.evaluator import evaluate
from alphadp.evaluation.plotting import plot_training_curves


@dataclass
class TrainResult:
    """Summary returned by `alphadp.train(...)`."""

    algo: str
    save_dir: Path
    best_model_path: Path
    last_model_path: Path
    best_eval_reward: float
    best_step: int
    best_metrics: dict[str, Any]
    train_history: pd.DataFrame
    eval_history: pd.DataFrame
    elapsed_s: float


def _save_json(path: Path, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def train(
    algo: str | type[BaseDPAlgorithm] | BaseDPAlgorithm = "PPO",
    env_config: EnvConfig | None = None,
    reward_fn: Callable[[RewardContext], np.ndarray] | RewardBuilder | None = None,
    total_steps: int | None = None,
    save_dir: str | Path | None = None,
    seed: int = 42,
    eval_every_steps: int | None = None,
    num_envs: int | None = None,
    rollout_steps: int = 128,
    gradient_steps_per_step: float | None = None,
    log_every_steps: int | None = None,
    eval_disturbance: DisturbanceConfig | str | None = None,
    algo_kwargs: dict[str, Any] | None = None,
    backbone: Any = None,
    backbone_kwargs: dict[str, Any] | None = None,
    device: str | torch.device = "auto",
    show_plot: bool = False,
    verbose: bool = True,
) -> TrainResult:
    """Train any built-in (`PPO`, `TD3`, `SAC`, `DDPG`, `TQC`) or custom `BaseDPAlgorithm`.

    Training logs, evaluation history, best model checkpoint, and last model checkpoint
    are saved in real time to `save_dir` (even if interrupted via Ctrl+C).
    """
    cfg = EnvConfig.from_dict(env_config.to_dict()) if env_config is not None else EnvConfig()

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Create or accept agent directly
    agent_kwargs = dict(algo_kwargs) if algo_kwargs is not None else {}
    if backbone is not None:
        agent_kwargs.setdefault("backbone", backbone)
    if backbone_kwargs is not None:
        agent_kwargs.setdefault("backbone_kwargs", backbone_kwargs)
    if isinstance(algo, BaseDPAlgorithm):
        agent = algo
        algo_key = agent.algo_name.strip().upper()
    elif isinstance(algo, type) and issubclass(algo, BaseDPAlgorithm):
        algo_key = algo.algo_name.strip().upper()
        agent = algo(obs_dim=cfg.obs_dim, act_dim=cfg.act_dim, device=device, **agent_kwargs)
    else:
        algo_key = str(algo).strip().upper()
        agent = create_agent(
            algo=algo_key,
            obs_dim=cfg.obs_dim,
            act_dim=cfg.act_dim,
            device=device,
            **agent_kwargs,
        )
    is_gpu = agent.device.type == "cuda"

    # Resolve defaults based on algorithm family & hardware
    rollout_len = int(rollout_steps)
    if rollout_len < 1:
        raise ValueError(f"rollout_steps must be >= 1, got {rollout_len}.")
    if agent.is_on_policy:
        n_envs = int(num_envs if num_envs is not None else (64 if is_gpu else 16))
        if n_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {n_envs}.")
        if n_envs * rollout_len < 2:
            raise ValueError(
                f"On-policy training requires num_envs * rollout_steps >= 2, got {n_envs} * {rollout_len} = {n_envs * rollout_len}."
            )
        tot_steps = int(total_steps if total_steps is not None else (2_000_000 if is_gpu else 245_760))
        eval_every = int(eval_every_steps if eval_every_steps is not None else max(n_envs * rollout_len, tot_steps // 8))
        log_every = int(log_every_steps if log_every_steps is not None else n_envs * rollout_len)
        grad_ratio = 1.0
    else:
        n_envs = int(num_envs if num_envs is not None else 8)
        if n_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {n_envs}.")
        tot_steps = int(total_steps if total_steps is not None else (200_000 if is_gpu else 60_000))
        eval_every = int(eval_every_steps if eval_every_steps is not None else max(2_000, tot_steps // 10))
        log_every = int(log_every_steps if log_every_steps is not None else max(500, tot_steps // 40))
        grad_ratio = float(gradient_steps_per_step if gradient_steps_per_step is not None else (0.5 if is_gpu else 0.25))
        if grad_ratio <= 0.0:
            raise ValueError(f"gradient_steps_per_step must be > 0, got {grad_ratio}.")

    # Default benchmark sea-state during evaluation
    if eval_disturbance is None:
        eval_dist: DisturbanceConfig | str = (
            DisturbanceConfig.moderate() if cfg.disturbance.enabled else DisturbanceConfig.calm()
        )
    else:
        eval_dist = eval_disturbance

    # Output paths
    out_dir = Path(save_dir) if save_dir is not None else Path(f"runs/{algo_key.lower()}_dp")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = out_dir / "best_model.pt"
    last_model_path = out_dir / "last_model.pt"
    train_hist_path = out_dir / "training_history.csv"
    eval_hist_path = out_dir / "eval_history.csv"
    best_eval_csv_path = out_dir / "best_eval_data.csv"
    best_summary_path = out_dir / "best_summary.json"
    config_json_path = out_dir / "config.json"
    curve_path = out_dir / "training_curve.png"

    meta_base: dict[str, Any] = {
        "algo": algo_key,
        "env_config": cfg.to_dict(),
        "algo_config": agent.get_config(),
        "seed": int(seed),
        "total_steps": int(tot_steps),
        "num_envs": int(n_envs),
    }
    if isinstance(reward_fn, RewardBuilder):
        if reward_fn.is_serializable:
            meta_base["reward_spec"] = reward_fn.to_dict()
        else:
            meta_base["reward_spec"] = {"type": "custom_callable", "name": reward_fn.name}
    elif reward_fn is not None:
        meta_base["reward_spec"] = {
            "type": "custom_callable",
            "name": getattr(reward_fn, "__name__", str(reward_fn)),
        }
    _save_json(config_json_path, meta_base)

    env = VecDPEnv(config=cfg, num_envs=n_envs, seed=seed, reward_fn=reward_fn)
    ep_returns: deque[float] = deque(maxlen=100)
    train_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []

    best_eval_reward = -np.inf
    best_step = 0
    best_metrics: dict[str, Any] = {}
    last_eval_step = 0
    last_metrics: dict[str, Any] = {}
    global_step = 0
    t_start = time.time()

    def _run_eval_and_save(step_now: int, mean_train_rew: float) -> None:
        nonlocal best_eval_reward, best_step, best_metrics, last_eval_step, last_metrics
        ev = evaluate(
            model=agent,
            mode="four_corner",
            env_config=cfg,
            disturbance=eval_dist,
            ekf_config=cfg.ekf,
            reward_fn=reward_fn,
            save_dir=None,
            seed=seed,
            save_plots=False,
            show_plots=False,
            verbose=False,
        )
        m = ev.metrics
        is_best = m["eval_reward"] > best_eval_reward
        elapsed = time.time() - t_start
        last_eval_step = int(step_now)
        last_metrics = dict(m)

        new_best_rew = float(max(best_eval_reward, m["eval_reward"]))
        new_best_step = int(step_now) if is_best else int(best_step)
        new_best_metrics = dict(m) if is_best else dict(best_metrics)

        meta = {
            **meta_base,
            "global_step": int(step_now),
            "last_eval_step": int(last_eval_step),
            "eval_metrics": last_metrics,
            "best_step": int(new_best_step),
            "best_eval_reward": new_best_rew,
            "best_eval_metrics": new_best_metrics,
        }
        agent.save(last_model_path, metadata=meta)

        if is_best:
            best_eval_reward = float(m["eval_reward"])
            best_step = int(step_now)
            best_metrics = dict(m)
            agent.save(best_model_path, metadata=meta)
            ev.signals.to_csv(best_eval_csv_path, index=False, encoding="utf-8-sig")
            _save_json(
                best_summary_path,
                {
                    "algo": algo_key,
                    "best_step": best_step,
                    "best_eval_reward": best_eval_reward,
                    "train_ep_rew": None if np.isnan(mean_train_rew) else float(mean_train_rew),
                    "eval_metrics": best_metrics,
                    "elapsed_s": float(elapsed),
                },
            )

        eval_records.append(
            {
                "global_step": int(step_now),
                "train_ep_rew": float(mean_train_rew),
                "eval_reward": float(m["eval_reward"]),
                "best_eval_reward": float(best_eval_reward),
                "mean_pos_err_m": float(m["mean_pos_err_m"]),
                "mean_yaw_err_deg": float(m["mean_yaw_err_deg"]),
                "max_end_pos_err_m": float(m["max_end_pos_err_m"]),
                "max_end_yaw_err_deg": float(m["max_end_yaw_err_deg"]),
                "ekf_pos_rmse_m": float(m["ekf_pos_rmse_m"]),
                "is_best": bool(is_best),
                "elapsed_s": float(elapsed),
            }
        )
        pd.DataFrame(eval_records).to_csv(eval_hist_path, index=False, encoding="utf-8-sig")

        if verbose:
            tag = " *BEST*" if is_best else ""
            tr_str = "    nan" if np.isnan(mean_train_rew) else f"{mean_train_rew:7.1f}"
            print(
                f"[{algo_key:4s}] Step {step_now:8,d}/{tot_steps:,d} | "
                f"TrainRew: {tr_str} | EvalRew: {m['eval_reward']:8.1f} | "
                f"PosErr: {m['mean_pos_err_m']:5.2f} m | YawErr: {m['mean_yaw_err_deg']:5.2f} deg | "
                f"EKF_RMSE: {m['ekf_pos_rmse_m']:.3f} m | {elapsed:5.1f}s{tag}"
            )

    if verbose:
        print(
            f"Starting AlphaDP training | Algo={algo_key} | Device={agent.device} | "
            f"ObsDim={cfg.obs_dim} | ActDim={cfg.act_dim} | NumEnvs={n_envs} | "
            f"TotalSteps={tot_steps:,d} | SaveDir={out_dir}"
        )

    # Initial baseline evaluation at step 0
    _run_eval_and_save(0, float("nan"))

    try:
        if agent.is_on_policy:
            total_updates = max(1, int(np.ceil(tot_steps / (n_envs * rollout_steps))))
            obs_buf = torch.zeros((rollout_steps, n_envs, cfg.obs_dim), dtype=torch.float32, device=agent.device)
            act_buf = torch.zeros((rollout_steps, n_envs, cfg.act_dim), dtype=torch.float32, device=agent.device)
            logp_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=agent.device)
            rew_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=agent.device)
            term_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=agent.device)
            val_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=agent.device)

            next_obs = torch.as_tensor(env.reset(seed=seed), dtype=torch.float32, device=agent.device)
            next_eval_step = eval_every

            for update in range(1, total_updates + 1):
                frac = (update - 1) / max(1, total_updates)
                a_lr, c_lr = agent.set_lr_fraction(frac)
                agent.set_eval_mode()

                for t in range(rollout_steps):
                    global_step += n_envs
                    obs_buf[t] = next_obs
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                    act_buf[t] = action
                    logp_buf[t] = logprob
                    val_buf[t] = value

                    obs_next_np, rewards_np, terminated_np, truncated_np, info = env.step(action.cpu().numpy())
                    if info["episode_returns"]:
                        ep_returns.extend(info["episode_returns"])

                    rew_t = torch.as_tensor(rewards_np * agent.rew_scale, dtype=torch.float32, device=agent.device)
                    if "truncated_idx" in info:
                        trunc_obs_t = torch.as_tensor(
                            info["truncated_final_obs"], dtype=torch.float32, device=agent.device
                        )
                        trunc_val_t = agent.get_value(trunc_obs_t)
                        trunc_idx_t = torch.as_tensor(info["truncated_idx"], dtype=torch.long, device=agent.device)
                        rew_t[trunc_idx_t] += agent.gamma * trunc_val_t

                    rew_buf[t] = rew_t
                    term_buf[t] = torch.as_tensor(
                        terminated_np | truncated_np, dtype=torch.float32, device=agent.device
                    )
                    next_obs = torch.as_tensor(obs_next_np, dtype=torch.float32, device=agent.device)

                with torch.no_grad():
                    next_value = agent.get_value(next_obs)
                    advantages = torch.zeros_like(rew_buf)
                    lastgaelam = 0.0
                    for t in reversed(range(rollout_steps)):
                        nextvalues = next_value if t == rollout_steps - 1 else val_buf[t + 1]
                        nextnonterminal = 1.0 - term_buf[t]
                        delta = rew_buf[t] + agent.gamma * nextvalues * nextnonterminal - val_buf[t]
                        lastgaelam = delta + agent.gamma * agent.gae_lambda * nextnonterminal * lastgaelam
                        advantages[t] = lastgaelam
                    returns = advantages + val_buf

                losses = agent.update(
                    obs_buf.reshape(-1, cfg.obs_dim),
                    act_buf.reshape(-1, cfg.act_dim),
                    logp_buf.reshape(-1),
                    advantages.reshape(-1),
                    returns.reshape(-1),
                )

                mean_tr = float(np.mean(ep_returns)) if len(ep_returns) > 0 else float("nan")
                train_records.append(
                    {
                        "global_step": int(global_step),
                        "train_ep_rew": mean_tr,
                        "actor_loss": losses["actor_loss"],
                        "critic_loss": losses["critic_loss"],
                        "actor_lr": float(a_lr),
                        "critic_lr": float(c_lr),
                        "best_eval_reward": float(best_eval_reward),
                        "elapsed_s": float(time.time() - t_start),
                    }
                )
                pd.DataFrame(train_records).to_csv(train_hist_path, index=False, encoding="utf-8-sig")

                if global_step >= next_eval_step or update == total_updates:
                    _run_eval_and_save(global_step, mean_tr)
                    next_eval_step = global_step + eval_every

        else:
            # Off-policy loop (DDPG, TD3, SAC, TQC)
            buffer = ReplayBuffer(
                capacity=int(getattr(agent, "buffer_size", 200_000)),
                obs_dim=cfg.obs_dim,
                act_dim=cfg.act_dim,
                seed=seed,
            )
            learning_starts = int(getattr(agent, "learning_starts", 2_000))
            batch_size = int(getattr(agent, "batch_size", 256))
            act_rng = np.random.default_rng(seed + 7)
            obs = env.reset(seed=seed)

            next_log_step = log_every
            next_eval_step = eval_every
            grad_credit = 0.0
            last_losses: dict[str, float] = {"actor_loss": float("nan"), "critic_loss": float("nan")}

            while global_step < tot_steps:
                frac = global_step / max(1, tot_steps)
                if hasattr(agent, "set_progress"):
                    agent.set_progress(frac)

                if global_step < learning_starts:
                    actions = act_rng.uniform(-1.0, 1.0, size=(n_envs, cfg.act_dim)).astype(np.float32)
                else:
                    agent.set_eval_mode()
                    actions = agent.select_action(obs, deterministic=False)

                obs_next, rewards, terminated, truncated, info = env.step(actions)
                if info["episode_returns"]:
                    ep_returns.extend(info["episode_returns"])

                # Replace auto-reset obs with exact post-step final_obs for done envs
                real_next_obs = obs_next.copy()
                if "done_idx" in info:
                    real_next_obs[info["done_idx"]] = info["final_obs"]

                buffer.add_batch(obs, actions, rewards, real_next_obs, terminated)
                obs = obs_next
                global_step += n_envs

                if len(buffer) >= max(learning_starts, batch_size):
                    grad_credit += grad_ratio * n_envs
                    n_grad = int(grad_credit)
                    if n_grad > 0:
                        grad_credit -= n_grad
                        agent.set_train_mode()
                        for _ in range(n_grad):
                            last_losses = agent.update(buffer)

                if global_step >= next_log_step or global_step >= tot_steps:
                    mean_tr = float(np.mean(ep_returns)) if len(ep_returns) > 0 else float("nan")
                    train_records.append(
                        {
                            "global_step": int(global_step),
                            "train_ep_rew": mean_tr,
                            "actor_loss": last_losses.get("actor_loss", float("nan")),
                            "critic_loss": last_losses.get("critic_loss", float("nan")),
                            "alpha": last_losses.get("alpha", float("nan")),
                            "best_eval_reward": float(best_eval_reward),
                            "elapsed_s": float(time.time() - t_start),
                        }
                    )
                    pd.DataFrame(train_records).to_csv(train_hist_path, index=False, encoding="utf-8-sig")
                    next_log_step = global_step + log_every

                if global_step >= next_eval_step or global_step >= tot_steps:
                    mean_tr = float(np.mean(ep_returns)) if len(ep_returns) > 0 else float("nan")
                    _run_eval_and_save(global_step, mean_tr)
                    next_eval_step = global_step + eval_every

    finally:
        # Always persist latest model and training curve plot even on KeyboardInterrupt
        agent.save(
            last_model_path,
            metadata={
                **meta_base,
                "global_step": int(global_step),
                "last_eval_step": int(last_eval_step),
                "eval_metrics": last_metrics,
                "best_step": int(best_step),
                "best_eval_reward": float(best_eval_reward),
                "best_eval_metrics": best_metrics,
            },
        )
        tdf = pd.DataFrame(train_records)
        edf = pd.DataFrame(eval_records)
        if len(edf) > 0:
            plot_training_curves(
                tdf,
                edf,
                save_path=curve_path,
                title=f"AlphaDP ({algo_key})",
                show=show_plot,
            )

    elapsed_total = time.time() - t_start
    if verbose:
        print(
            f"Finished {algo_key} training in {elapsed_total:.1f}s | "
            f"Best step={best_step:,d} | Best Eval Reward={best_eval_reward:.2f} | "
            f"Best checkpoint: {best_model_path}"
        )

    return TrainResult(
        algo=algo_key,
        save_dir=out_dir,
        best_model_path=best_model_path,
        last_model_path=last_model_path,
        best_eval_reward=best_eval_reward,
        best_step=best_step,
        best_metrics=best_metrics,
        train_history=pd.DataFrame(train_records),
        eval_history=pd.DataFrame(eval_records),
        elapsed_s=elapsed_total,
    )
