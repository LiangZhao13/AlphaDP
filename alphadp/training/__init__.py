"""Unified trainer for PPO, TD3, SAC, DDPG, and TQC with real-time persistence."""

from alphadp.training.trainer import TrainResult, train

__all__ = ["TrainResult", "train"]
