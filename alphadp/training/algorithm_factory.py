# -*- coding: utf-8 -*-
"""
Algorithm factory for AlphaDP.

Built-in algorithms:
    - SAC
    - TD3
    - DDPG
    - TQC

Extension interfaces:
    1) Custom algorithm
       - config["custom_algorithm_class"] = MyAlgorithmClass
       - config["custom_algorithm_factory"] = make_my_algorithm

    2) Custom neural network / policy
       - config["custom_policy_class"] = MyPolicyClass
       - config["custom_features_extractor_class"] = MyFeatureExtractor
       - config["custom_features_extractor_kwargs"] = {...}
       - config["custom_policy_kwargs"] = {...}

The default behavior is unchanged when no custom interface is provided.
"""

import inspect
import numpy as np

from stable_baselines3 import SAC, TD3, DDPG
from stable_baselines3.common.noise import NormalActionNoise
from sb3_contrib import TQC


BUILTIN_ALGORITHMS = {
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG,
    "TQC": TQC,
}


def _get_from_config(config, training_cfg, key, default=None):
    """
    Read an extension option from top-level config first, then from config['training'].
    This makes notebook-level customization simple while preserving yaml usage.
    """
    if key in config:
        return config.get(key, default)
    return training_cfg.get(key, default)


def _resolve_activation_fn(activation_fn):
    """
    Convert a string activation function name to a torch.nn class.

    Examples
    --------
    "relu" -> torch.nn.ReLU
    "tanh" -> torch.nn.Tanh

    A callable/class can also be passed directly.
    """
    if activation_fn is None:
        return None

    if callable(activation_fn):
        return activation_fn

    try:
        import torch.nn as nn
    except Exception as exc:
        raise ImportError("torch is required when using activation_fn.") from exc

    name = str(activation_fn).lower()
    mapping = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "elu": nn.ELU,
        "leaky_relu": nn.LeakyReLU,
        "leakyrelu": nn.LeakyReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "swish": nn.SiLU,
    }

    if name not in mapping:
        raise ValueError(
            f"Unsupported activation_fn: {activation_fn}. "
            f"Available names are: {list(mapping.keys())}. "
            "You can also pass a torch.nn activation class directly."
        )

    return mapping[name]


def make_action_noise(env, training_cfg):
    """
    Build action noise for TD3/DDPG or custom off-policy algorithms.
    """
    use_action_noise = training_cfg.get("use_action_noise", False)

    if not use_action_noise:
        return None

    noise_std = training_cfg.get("action_noise_std", 0.1)
    n_actions = env.action_space.shape[-1]

    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=float(noise_std) * np.ones(n_actions)
    )

    return action_noise


def make_policy_kwargs(config):
    """
    Build policy_kwargs for SB3 algorithms.

    Supported default/custom entries:
        training.net_arch
        training.activation_fn
        training.policy_kwargs
        config/custom_policy_kwargs
        config/custom_features_extractor_class
        config/custom_features_extractor_kwargs
    """
    training_cfg = config.get("training", {})

    policy_kwargs = {}

    net_arch = training_cfg.get("net_arch", [256, 256, 256])
    if net_arch is not None:
        policy_kwargs["net_arch"] = net_arch

    activation_fn = training_cfg.get("activation_fn", None)
    activation_fn = _resolve_activation_fn(activation_fn)
    if activation_fn is not None:
        policy_kwargs["activation_fn"] = activation_fn

    extra_policy_kwargs = training_cfg.get("policy_kwargs", None)
    if extra_policy_kwargs is not None:
        if not isinstance(extra_policy_kwargs, dict):
            raise TypeError("training['policy_kwargs'] must be a dictionary.")
        policy_kwargs.update(extra_policy_kwargs)

    custom_policy_kwargs = _get_from_config(
        config, training_cfg, "custom_policy_kwargs", None
    )
    if custom_policy_kwargs is not None:
        if not isinstance(custom_policy_kwargs, dict):
            raise TypeError("custom_policy_kwargs must be a dictionary.")
        policy_kwargs.update(custom_policy_kwargs)

    features_extractor_class = _get_from_config(
        config, training_cfg, "custom_features_extractor_class", None
    )
    if features_extractor_class is not None:
        if not callable(features_extractor_class):
            raise TypeError("custom_features_extractor_class must be a class/callable.")
        policy_kwargs["features_extractor_class"] = features_extractor_class

    features_extractor_kwargs = _get_from_config(
        config, training_cfg, "custom_features_extractor_kwargs", None
    )
    if features_extractor_kwargs is not None:
        if not isinstance(features_extractor_kwargs, dict):
            raise TypeError("custom_features_extractor_kwargs must be a dictionary.")
        policy_kwargs["features_extractor_kwargs"] = features_extractor_kwargs

    return policy_kwargs


def make_common_kwargs(env, config):
    """
    Build common keyword arguments used by SB3 off-policy algorithms.
    """
    training_cfg = config.get("training", {})

    policy = _get_from_config(
        config,
        training_cfg,
        "custom_policy_class",
        training_cfg.get("policy", "MlpPolicy")
    )

    common_kwargs = dict(
        policy=policy,
        env=env,
        learning_rate=training_cfg.get("learning_rate", 3e-4),
        buffer_size=training_cfg.get("buffer_size", 300_000),
        learning_starts=training_cfg.get("learning_starts", 10_000),
        batch_size=training_cfg.get("batch_size", 256),
        tau=training_cfg.get("tau", 0.005),
        gamma=training_cfg.get("gamma", 0.995),
        train_freq=training_cfg.get("train_freq", 1),
        gradient_steps=training_cfg.get("gradient_steps", 1),
        policy_kwargs=make_policy_kwargs(config),
        verbose=training_cfg.get("verbose", 0),
        seed=training_cfg.get("seed", 42),
        device=training_cfg.get("device", "auto"),
    )

    if training_cfg.get("tensorboard_log", None) is not None:
        common_kwargs["tensorboard_log"] = training_cfg.get("tensorboard_log")

    return common_kwargs


def make_algorithm_specific_kwargs(algo_name, env, config):
    """
    Build algorithm-specific kwargs for built-in algorithms or custom subclasses.
    """
    training_cfg = config.get("training", {})
    algo_name = str(algo_name).upper()

    algo_kwargs = {}

    if algo_name == "SAC":
        algo_kwargs.update(
            ent_coef=training_cfg.get("ent_coef", 0.05),
        )

    elif algo_name == "TD3":
        algo_kwargs.update(
            action_noise=make_action_noise(env, training_cfg),
        )

    elif algo_name == "DDPG":
        algo_kwargs.update(
            action_noise=make_action_noise(env, training_cfg),
        )

    elif algo_name == "TQC":
        algo_kwargs.update(
            ent_coef=training_cfg.get("ent_coef", 0.05),
            top_quantiles_to_drop_per_net=training_cfg.get(
                "top_quantiles_to_drop_per_net", 2
            ),
        )

    else:
        raise ValueError(
            f"Unsupported base algorithm: {algo_name}. "
            f"Supported base algorithms are: {list(BUILTIN_ALGORITHMS.keys())}."
        )

    extra_algo_kwargs = training_cfg.get("algorithm_kwargs", None)
    if extra_algo_kwargs is not None:
        if not isinstance(extra_algo_kwargs, dict):
            raise TypeError("training['algorithm_kwargs'] must be a dictionary.")
        algo_kwargs.update(extra_algo_kwargs)

    return algo_kwargs


def _call_custom_algorithm_factory(factory, payload):
    """
    Call a custom factory with only the arguments it declares.

    Recommended factory signature:
        def make_my_algorithm(env, config, common_kwargs, base_algorithm_kwargs):
            ...
    """
    if not callable(factory):
        raise TypeError("custom_algorithm_factory must be callable.")

    signature = inspect.signature(factory)
    parameters = signature.parameters

    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in parameters.values()
    )

    if accepts_kwargs:
        return factory(**payload)

    accepted_payload = {
        key: value
        for key, value in payload.items()
        if key in parameters
    }

    return factory(**accepted_payload)


def make_custom_algorithm(algo_name, env, config, common_kwargs):
    """
    Build a custom algorithm from class or factory.

    Option A: custom class
        config["custom_algorithm_class"] = MySAC
        config["training"]["custom_algorithm_base"] = "SAC"
        config["training"]["custom_algorithm_kwargs"] = {...}

    Option B: custom factory
        config["custom_algorithm_factory"] = make_my_algorithm
    """
    training_cfg = config.get("training", {})

    custom_algorithm_factory = _get_from_config(
        config, training_cfg, "custom_algorithm_factory", None
    )
    custom_algorithm_class = _get_from_config(
        config, training_cfg, "custom_algorithm_class", None
    )

    if custom_algorithm_factory is None and custom_algorithm_class is None:
        return None

    base_algo_name = str(
        _get_from_config(
            config,
            training_cfg,
            "custom_algorithm_base",
            training_cfg.get("base_algorithm", "SAC")
        )
    ).upper()

    base_algorithm_kwargs = make_algorithm_specific_kwargs(
        base_algo_name, env, config
    )

    custom_algorithm_kwargs = _get_from_config(
        config, training_cfg, "custom_algorithm_kwargs", {}
    )
    if custom_algorithm_kwargs is None:
        custom_algorithm_kwargs = {}
    if not isinstance(custom_algorithm_kwargs, dict):
        raise TypeError("custom_algorithm_kwargs must be a dictionary.")

    if custom_algorithm_factory is not None:
        payload = dict(
            algo_name=algo_name,
            base_algo_name=base_algo_name,
            env=env,
            config=config,
            training_cfg=training_cfg,
            common_kwargs=dict(common_kwargs),
            base_algorithm_kwargs=dict(base_algorithm_kwargs),
            custom_algorithm_kwargs=dict(custom_algorithm_kwargs),
        )
        model = _call_custom_algorithm_factory(custom_algorithm_factory, payload)
    else:
        if not callable(custom_algorithm_class):
            raise TypeError("custom_algorithm_class must be a class/callable.")

        kwargs = dict(common_kwargs)
        kwargs.update(base_algorithm_kwargs)
        kwargs.update(custom_algorithm_kwargs)
        model = custom_algorithm_class(**kwargs)

    required_methods = ["learn", "save"]
    for method_name in required_methods:
        if not hasattr(model, method_name):
            raise TypeError(
                f"The custom algorithm object must have a '{method_name}' method."
            )

    return model


def make_builtin_algorithm(algo_name, env, config, common_kwargs):
    """
    Build one of the built-in algorithms.
    """
    algo_name = str(algo_name).upper()

    if algo_name not in BUILTIN_ALGORITHMS:
        raise ValueError(
            f"Unsupported algorithm: {algo_name}. "
            f"Supported built-in algorithms are: {list(BUILTIN_ALGORITHMS.keys())}. "
            "For a custom algorithm, set config['custom_algorithm_class'] "
            "or config['custom_algorithm_factory']."
        )

    algorithm_class = BUILTIN_ALGORITHMS[algo_name]

    kwargs = dict(common_kwargs)
    kwargs.update(make_algorithm_specific_kwargs(algo_name, env, config))

    return algorithm_class(**kwargs)


def make_algorithm(algo_name, env, config):
    """
    Create an algorithm object.

    The function first checks whether a custom algorithm is provided.
    If not, it falls back to built-in SAC / TD3 / DDPG / TQC.
    """
    algo_name = str(algo_name).upper()
    common_kwargs = make_common_kwargs(env, config)

    custom_model = make_custom_algorithm(
        algo_name=algo_name,
        env=env,
        config=config,
        common_kwargs=common_kwargs,
    )

    if custom_model is not None:
        return custom_model

    return make_builtin_algorithm(
        algo_name=algo_name,
        env=env,
        config=config,
        common_kwargs=common_kwargs,
    )