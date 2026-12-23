"""Evaluation and diagnostic plotting modules for AlphaDP."""

from alphadp.evaluation.evaluator import EvalResult, evaluate
from alphadp.evaluation.plotting import (
    animate_trajectory,
    plot_controller_comparison,
    plot_disturbances,
    plot_ekf_diagnostics,
    plot_eval_report,
    plot_tracking_and_thrusters,
    plot_training_curves,
    plot_trajectory,
)

__all__ = [
    "EvalResult",
    "evaluate",
    "plot_training_curves",
    "plot_trajectory",
    "plot_tracking_and_thrusters",
    "plot_ekf_diagnostics",
    "plot_disturbances",
    "plot_eval_report",
    "animate_trajectory",
    "plot_controller_comparison",
]
