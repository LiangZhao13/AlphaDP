# -*- coding: utf-8 -*-
"""Single-target evaluation utility."""

import numpy as np
from stable_baselines3 import SAC
from alphadp.env.dp_env import DPDirectRLEnv
from alphadp.evaluation.metrics import summarize_single_target


def evaluate_single_target(model, config, eta0=None, eta_ref=None, disturbance_options=None, deterministic=True):
    """Run a single-target evaluation and return history plus metrics.

    eta0 and eta_ref use [x, y, psi_deg] by default.
    """
    env = DPDirectRLEnv(config=config, train_mode=False)
    options = {"angles_in_deg": True}
    if eta0 is not None:
        options["eta0"] = eta0
    if eta_ref is not None:
        options["eta_ref"] = eta_ref
    if disturbance_options:
        options.update(disturbance_options)
    obs, info = env.reset(seed=int(config.get("training", {}).get("seed", 42)) + 2000, options=options)

    history = {k: [] for k in [
        "t", "eta", "eta_ref", "nu", "n_prop", "n_max", "pos_err", "yaw_err_deg", "speed_norm",
        "energy_cost", "reward", "is_success", "tau_env", "tau_thruster"
    ]}
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        history["t"].append(env.step_count * env.h)
        history["eta"].append(info["eta"].copy())
        history["eta_ref"].append(info["eta_ref"].copy())
        history["nu"].append(info["nu"].copy())
        history["n_prop"].append(info["n_prop"].copy())
        history["n_max"].append(env.thrusters.n_max.copy())
        history["pos_err"].append(info["pos_err"])
        history["yaw_err_deg"].append(info["yaw_err_deg"])
        history["speed_norm"].append(info["speed_norm"])
        history["energy_cost"].append(info["energy_cost"])
        history["reward"].append(reward)
        history["is_success"].append(info["is_success"])
        history["tau_env"].append(info["tau_env"].copy())
        history["tau_thruster"].append(info["tau_thruster"].copy())

    metrics = summarize_single_target(history)
    env.close()
    return history, metrics


def load_sac_model(model_path, env=None):
    return SAC.load(model_path, env=env)
