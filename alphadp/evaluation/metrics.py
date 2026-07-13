# -*- coding: utf-8 -*-
"""Evaluation metrics for single-target DP tests."""

import numpy as np


def summarize_single_target(history):
    pos_err = np.array(history["pos_err"], dtype=float)
    yaw_err = np.array(history["yaw_err_deg"], dtype=float)
    energy = np.array(history["energy_cost"], dtype=float)
    n_prop = np.array(history["n_prop"], dtype=float)
    n_max = np.array(history["n_max"], dtype=float)
    sat_ratio = float(np.mean(np.abs(n_prop) >= 0.99 * n_max)) if len(n_prop) else 0.0
    return {
        "success": bool(history["is_success"][-1]) if history["is_success"] else False,
        "mean_position_error": float(np.mean(pos_err)) if len(pos_err) else np.nan,
        "final_position_error": float(pos_err[-1]) if len(pos_err) else np.nan,
        "mean_heading_error_deg": float(np.mean(yaw_err)) if len(yaw_err) else np.nan,
        "final_heading_error_deg": float(yaw_err[-1]) if len(yaw_err) else np.nan,
        "cumulative_energy_cost": float(np.sum(energy)) if len(energy) else 0.0,
        "mean_energy_cost": float(np.mean(energy)) if len(energy) else 0.0,
        "thruster_saturation_ratio": sat_ratio,
        "steps": len(pos_err),
    }
