"""Base interface for classical Dynamic Positioning (DP) controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseDPController(ABC):
    """Common interface for classical DP controllers (PID, MPC, etc.)."""

    algo_name: str = "CONTROLLER"

    def reset(self) -> None:
        """Reset any internal controller state (integrators, warm-starts, filters)."""

    @abstractmethod
    def compute_action(
        self,
        eta_est: np.ndarray,
        nu_est: np.ndarray,
        eta_ref: np.ndarray,
        n_prop: np.ndarray,
        bias_body_est: np.ndarray | None = None,
        dt: float = 0.5,
        nu_ref: np.ndarray | None = None,
        nu_ref_dot: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return normalized thruster action in `[-1, 1]` of shape `(m,)`."""

    def set_eval_mode(self) -> None:
        return None

    def set_train_mode(self) -> None:
        return None
