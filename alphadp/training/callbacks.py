# -*- coding: utf-8 -*-
"""Training callbacks."""

import os
import csv
import time
from collections import deque
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeLoggerCallback(BaseCallback):
    def __init__(self, print_every_episodes=10, csv_path="training_log.csv", rolling_window=100, verbose=0):
        super().__init__(verbose)
        self.print_every_episodes = print_every_episodes
        self.csv_path = csv_path
        self.rolling_window = rolling_window
        self.episode_count = 0
        self.ep_rewards = deque(maxlen=rolling_window)
        self.ep_lengths = deque(maxlen=rolling_window)
        self.success_count_interval = 0
        self.episode_count_interval = 0
        self.start_time = None

    def _on_training_start(self):
        self.start_time = time.time()
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "episodes", "total_timesteps", "time_elapsed_sec", "fps",
                    "ep_len_mean", "ep_rew_mean", "success_count", "success_rate",
                    "actor_loss", "critic_loss", "ent_coef", "ent_coef_loss",
                    "learning_rate", "n_updates"
                ])

    def _safe_metric(self, key, default=np.nan):
        value = self.model.logger.name_to_value.get(key, default)
        return default if value is None else value

    @staticmethod
    def _format_value(value, fmt_type="float"):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "NA"
        if fmt_type == "int":
            return f"{int(value)}"
        if fmt_type == "sci":
            return f"{value:.3e}"
        if fmt_type == "pct":
            return f"{100.0 * value:.1f}%"
        return f"{value:.4f}"

    def _print_and_write(self):
        time_elapsed = time.time() - self.start_time
        fps = self.num_timesteps / max(time_elapsed, 1e-8)
        actor_loss = self._safe_metric("train/actor_loss")
        critic_loss = self._safe_metric("train/critic_loss")
        ent_coef = self._safe_metric("train/ent_coef")
        ent_coef_loss = self._safe_metric("train/ent_coef_loss")
        learning_rate = self._safe_metric("train/learning_rate")
        n_updates = self._safe_metric("train/n_updates")
        ep_len_mean = float(np.mean(self.ep_lengths)) if self.ep_lengths else np.nan
        ep_rew_mean = float(np.mean(self.ep_rewards)) if self.ep_rewards else np.nan
        success_rate = self.success_count_interval / max(self.episode_count_interval, 1)
        row = [
            self.episode_count, int(self.num_timesteps), round(time_elapsed, 2), round(fps, 2),
            ep_len_mean, ep_rew_mean, self.success_count_interval, success_rate,
            actor_loss, critic_loss, ent_coef, ent_coef_loss, learning_rate, n_updates
        ]
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        print(
            f"episodes={self.episode_count:4d} | timesteps={int(self.num_timesteps):7d} | "
            f"time={time_elapsed:7.1f}s | fps={fps:6.1f} | "
            f"ep_len_mean={ep_len_mean:7.2f} | ep_rew_mean={ep_rew_mean:11.3f} | "
            f"success={self.success_count_interval:2d}/{self.episode_count_interval:2d} | "
            f"success_rate={self._format_value(success_rate, 'pct'):>7s} | "
            f"actor_loss={self._format_value(actor_loss, 'sci'):>11s} | "
            f"critic_loss={self._format_value(critic_loss, 'sci'):>11s} | "
            f"ent_coef={self._format_value(ent_coef):>8s} | "
            f"ent_coef_loss={self._format_value(ent_coef_loss):>8s} | "
            f"lr={self._format_value(learning_rate):>8s} | "
            f"n_updates={self._format_value(n_updates, 'int'):>6s}"
        )
        self.success_count_interval = 0
        self.episode_count_interval = 0

    def _on_step(self):
        for info in self.locals.get("infos", []) or []:
            if isinstance(info, dict) and "episode" in info:
                self.episode_count += 1
                self.episode_count_interval += 1
                self.ep_rewards.append(info["episode"]["r"])
                self.ep_lengths.append(info["episode"]["l"])
                if bool(info.get("is_success", False)):
                    self.success_count_interval += 1
                if self.episode_count % self.print_every_episodes == 0:
                    self._print_and_write()
        return True
