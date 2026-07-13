# -*- coding: utf-8 -*-
"""
Unified training entry for the AlphaDP testbed.

Supported algorithms:
    - SAC
    - TD3
    - DDPG
    - TQC

This file does not define the environment dynamics.
It only handles:
    1. loading configs
    2. creating train/eval environments
    3. creating the selected DRL algorithm
    4. setting callbacks
    5. training and saving the model

New feature:
    - Support custom reward through config["custom_reward_factory"]

Example:
    config["custom_reward_factory"] = make_custom_reward
    model, save_dir = train_drl(config=config)

The custom_reward_factory should be a function that returns a new reward object:

    def make_custom_reward():
        return MyCustomDPReward(...)

This is better than passing a single reward instance because each environment
will get its own independent reward object.
"""

import os
from pathlib import Path
from copy import deepcopy

import yaml

from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from alphadp.env.dp_env import DPDirectRLEnv
from alphadp.training.algorithm_factory import make_algorithm
from alphadp.training.callbacks import EpisodeLoggerCallback


# =========================================================
# 1. Config utilities
# =========================================================

def get_project_root():
    """
    Return the package root:
        .../alphadp/

    This assumes this file is located at:
        alphadp/training/train.py
    """
    return Path(__file__).resolve().parents[1]


def load_yaml(path):
    """
    Load a yaml file.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Cannot find yaml file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base, update):
    """
    Recursively update a dictionary.

    Example:
        base = {"a": {"b": 1, "c": 2}}
        update = {"a": {"b": 3}}
        result = {"a": {"b": 3, "c": 2}}
    """
    if update is None:
        return base

    for key, value in update.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            deep_update(base[key], value)
        else:
            base[key] = value

    return base


def load_default_config(
    env_config_path=None,
    reward_config_path=None,
    success_config_path=None,
    training_config_path=None,
):
    """
    Load default config files and merge them into one config dictionary.

    Default files:
        alphadp/configs/default_env.yaml
        alphadp/configs/default_reward.yaml
        alphadp/configs/default_success.yaml
        alphadp/configs/default_training.yaml

    Returns
    -------
    config : dict
        Merged config dictionary.
    """
    root = get_project_root()
    config_dir = root / "configs"

    env_config_path = env_config_path or config_dir / "default_env.yaml"
    reward_config_path = reward_config_path or config_dir / "default_reward.yaml"
    success_config_path = success_config_path or config_dir / "default_success.yaml"
    training_config_path = training_config_path or config_dir / "default_training.yaml"

    config = {}

    for path in [
        env_config_path,
        reward_config_path,
        success_config_path,
        training_config_path,
    ]:
        cfg_part = load_yaml(path)
        config = deep_update(config, cfg_part)

    return config


# =========================================================
# 2. Custom reward utility
# =========================================================

def build_reward_fn(config):
    """
    Build a reward object for one environment.

    Recommended usage:
        config["custom_reward_factory"] = make_custom_reward

    where:
        def make_custom_reward():
            return MyCustomDPReward(...)

    This function also supports:
        config["custom_reward_fn"] = reward_instance

    However, custom_reward_factory is more recommended because each environment
    can get an independent reward object.
    """
    reward_factory = config.get("custom_reward_factory", None)

    if reward_factory is not None:
        if not callable(reward_factory):
            raise TypeError(
                "config['custom_reward_factory'] must be callable, "
                "for example: config['custom_reward_factory'] = make_custom_reward"
            )

        reward_fn = reward_factory()

        if not hasattr(reward_fn, "compute"):
            raise TypeError(
                "The object returned by custom_reward_factory must have a compute(data) method."
            )

        return reward_fn

    reward_fn = config.get("custom_reward_fn", None)

    if reward_fn is not None:
        if not hasattr(reward_fn, "compute"):
            raise TypeError(
                "config['custom_reward_fn'] must be a reward object with a compute(data) method."
            )

        # Try to create an independent copy for each environment.
        # If deepcopy fails, fall back to the original object.
        try:
            return deepcopy(reward_fn)
        except Exception:
            return reward_fn

    return None


# =========================================================
# 3. Environment factory
# =========================================================

def make_train_env(rank, config):
    """
    Create one training environment for DummyVecEnv.

    Parameters
    ----------
    rank : int
        Environment rank for seed offset.
    config : dict
        Full config dictionary.
    """
    def _init():
        training_cfg = config.get("training", {})
        seed = int(training_cfg.get("seed", 42))

        reward_fn = build_reward_fn(config)

        env = DPDirectRLEnv(
            config=config,
            reward_fn=reward_fn,
            train_mode=True
        )

        env.reset(seed=seed + rank)

        return env

    return _init


def make_eval_env(config):
    """
    Create one evaluation environment for EvalCallback.
    """
    def _init():
        training_cfg = config.get("training", {})
        seed = int(training_cfg.get("seed", 42))

        reward_fn = build_reward_fn(config)

        env = DPDirectRLEnv(
            config=config,
            reward_fn=reward_fn,
            train_mode=False
        )

        env.reset(seed=seed + 1000)

        return env

    return _init


# =========================================================
# 4. Main training function
# =========================================================

def train_drl(config=None, config_paths=None):
    """
    Unified training function for SAC / TD3 / DDPG / TQC.

    Parameters
    ----------
    config : dict, optional
        Directly provided config dictionary. This is useful in notebooks.

    config_paths : dict, optional
        Paths for custom yaml config files. Example:
            config_paths = {
                "env": ".../default_env.yaml",
                "reward": ".../default_reward.yaml",
                "success": ".../default_success.yaml",
                "training": ".../default_training.yaml",
            }

    Returns
    -------
    model :
        Trained SB3 model.

    save_dir : str
        Directory where model and logs are saved.
    """

    # -----------------------------------------------------
    # 1) Load config
    # -----------------------------------------------------
    if config is None:
        config_paths = {} if config_paths is None else config_paths

        config = load_default_config(
            env_config_path=config_paths.get("env"),
            reward_config_path=config_paths.get("reward"),
            success_config_path=config_paths.get("success"),
            training_config_path=config_paths.get("training"),
        )
    else:
        config = deepcopy(config)

    training_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})

    # -----------------------------------------------------
    # 2) Basic training settings
    # -----------------------------------------------------
    algo_name = str(training_cfg.get("algorithm", "SAC")).upper()

    seed = int(training_cfg.get("seed", 42))
    n_envs = int(training_cfg.get("n_envs", 4))
    total_timesteps = int(training_cfg.get("total_timesteps", 1_000_000))

    save_dir = str(training_cfg.get("save_dir", "./results"))
    model_name = str(training_cfg.get("model_name", f"{algo_name}_dp_model"))

    os.makedirs(save_dir, exist_ok=True)

    csv_log_path = os.path.join(save_dir, "training_log.csv")
    best_model_dir = os.path.join(save_dir, "best_model")
    eval_log_dir = os.path.join(save_dir, "eval_log")
    checkpoint_dir = os.path.join(save_dir, "checkpoints")

    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # -----------------------------------------------------
    # 3) Print custom reward status
    # -----------------------------------------------------
    use_custom_reward = (
        config.get("custom_reward_factory", None) is not None
        or config.get("custom_reward_fn", None) is not None
    )

    if use_custom_reward:
        print("Custom reward: enabled")
    else:
        print("Custom reward: disabled, using DefaultDPReward")

    # -----------------------------------------------------
    # 4) Create environments
    # -----------------------------------------------------
    train_env = DummyVecEnv(
        [make_train_env(i, config) for i in range(n_envs)]
    )
    train_env = VecMonitor(train_env)

    eval_env = DummyVecEnv(
        [make_eval_env(config)]
    )
    eval_env = VecMonitor(eval_env)

    # -----------------------------------------------------
    # 5) Create algorithm
    # -----------------------------------------------------
    model = make_algorithm(
        algo_name=algo_name,
        env=train_env,
        config=config
    )

    # -----------------------------------------------------
    # 6) Callbacks
    # -----------------------------------------------------
    eval_freq = int(
        eval_cfg.get(
            "eval_freq",
            training_cfg.get("eval_freq", 10_000)
        )
    )

    n_eval_episodes = int(
        eval_cfg.get(
            "n_eval_episodes",
            training_cfg.get("n_eval_episodes", 5)
        )
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_log_dir,
        eval_freq=max(eval_freq // n_envs, 1),
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
        verbose=int(training_cfg.get("eval_verbose", 0))
    )

    checkpoint_freq = int(
        training_cfg.get("checkpoint_freq", 50_000)
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(checkpoint_freq // n_envs, 1),
        save_path=checkpoint_dir,
        name_prefix=model_name
    )

    episode_logger_callback = EpisodeLoggerCallback(
        print_every_episodes=int(training_cfg.get("print_every_episodes", 10)),
        csv_path=csv_log_path,
        rolling_window=int(training_cfg.get("rolling_window", 100))
    )

    callbacks = [
        eval_callback,
        checkpoint_callback,
        episode_logger_callback
    ]

    # -----------------------------------------------------
    # 7) Training
    # -----------------------------------------------------
    print("=" * 80)
    print(f"Start training algorithm: {algo_name}")
    print(f"Total timesteps: {total_timesteps}")
    print(f"Number of environments: {n_envs}")
    print(f"Seed: {seed}")
    print(f"Save directory: {save_dir}")
    print("=" * 80)

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=bool(training_cfg.get("progress_bar", False))
    )

    # -----------------------------------------------------
    # 8) Save final model
    # -----------------------------------------------------
    final_model_path = os.path.join(save_dir, f"{model_name}_final")
    model.save(final_model_path)

    train_env.close()
    eval_env.close()

    print("=" * 80)
    print("Training completed.")
    print(f"Final model saved to: {final_model_path}.zip")
    print(f"Best model directory: {best_model_dir}")
    print(f"CSV log file: {csv_log_path}")
    print("=" * 80)

    return model, save_dir


# =========================================================
# 5. Convenience wrappers
# =========================================================

def train_sac(config=None, config_paths=None):
    """
    Convenience function for SAC training.
    """
    if config is None:
        config = load_default_config(
            env_config_path=None if config_paths is None else config_paths.get("env"),
            reward_config_path=None if config_paths is None else config_paths.get("reward"),
            success_config_path=None if config_paths is None else config_paths.get("success"),
            training_config_path=None if config_paths is None else config_paths.get("training"),
        )
    else:
        config = deepcopy(config)

    config.setdefault("training", {})
    config["training"]["algorithm"] = "SAC"
    config["training"]["use_action_noise"] = False

    return train_drl(config=config)


def train_td3(config=None, config_paths=None):
    """
    Convenience function for TD3 training.
    TD3 usually needs action noise for exploration.
    """
    if config is None:
        config = load_default_config(
            env_config_path=None if config_paths is None else config_paths.get("env"),
            reward_config_path=None if config_paths is None else config_paths.get("reward"),
            success_config_path=None if config_paths is None else config_paths.get("success"),
            training_config_path=None if config_paths is None else config_paths.get("training"),
        )
    else:
        config = deepcopy(config)

    config.setdefault("training", {})
    config["training"]["algorithm"] = "TD3"
    config["training"]["use_action_noise"] = True

    return train_drl(config=config)


def train_ddpg(config=None, config_paths=None):
    """
    Convenience function for DDPG training.
    DDPG usually needs action noise for exploration.
    """
    if config is None:
        config = load_default_config(
            env_config_path=None if config_paths is None else config_paths.get("env"),
            reward_config_path=None if config_paths is None else config_paths.get("reward"),
            success_config_path=None if config_paths is None else config_paths.get("success"),
            training_config_path=None if config_paths is None else config_paths.get("training"),
        )
    else:
        config = deepcopy(config)

    config.setdefault("training", {})
    config["training"]["algorithm"] = "DDPG"
    config["training"]["use_action_noise"] = True

    return train_drl(config=config)


def train_tqc(config=None, config_paths=None):
    """
    Convenience function for TQC training.
    """
    if config is None:
        config = load_default_config(
            env_config_path=None if config_paths is None else config_paths.get("env"),
            reward_config_path=None if config_paths is None else config_paths.get("reward"),
            success_config_path=None if config_paths is None else config_paths.get("success"),
            training_config_path=None if config_paths is None else config_paths.get("training"),
        )
    else:
        config = deepcopy(config)

    config.setdefault("training", {})
    config["training"]["algorithm"] = "TQC"
    config["training"]["use_action_noise"] = False

    return train_drl(config=config)


# =========================================================
# 6. Script entry
# =========================================================

if __name__ == "__main__":
    config = load_default_config()
    train_drl(config=config)