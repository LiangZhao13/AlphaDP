"""Body-frame observation builder supporting single (1D) and batched (2D) inputs."""

from __future__ import annotations

import numpy as np

from alphadp.physics.math_utils import ssa

ACCEL_OBS_SCALE = np.array([0.05, 0.05, 0.01], dtype=np.float64)
BIAS_OBS_SCALE = ACCEL_OBS_SCALE  # Backward-compatible alias


def build_observation(
    eta_est: np.ndarray,
    nu_est: np.ndarray,
    n_prop: np.ndarray,
    prev_action: np.ndarray,
    eta_ref: np.ndarray,
    n_max: np.ndarray,
    bias_body_est: np.ndarray | None = None,
    include_bias: bool = True,
    nu_ref: np.ndarray | None = None,
    include_ref_vel: bool = True,
) -> np.ndarray:
    """Construct body-frame DP observation vector (23-dim default with ref vel & EKF bias).

    `nu_ref` (when supplied) is expressed in the vessel's current body frame
    `R(psi_est)^T @ eta_d_dot`, matching `nu_est`. Works identically for single
    state `(3,)` and batched states `(N, 3)`.
    """
    e_n = eta_ref[..., 0] - eta_est[..., 0]
    e_e = eta_ref[..., 1] - eta_est[..., 1]
    e_psi = ssa(eta_ref[..., 2] - eta_est[..., 2])

    psi_est = eta_est[..., 2]
    cpsi = np.cos(psi_est)
    spsi = np.sin(psi_est)

    # Rotate North/East tracking error into vessel body frame R(psi)^T
    e_x_b = cpsi * e_n + spsi * e_e
    e_y_b = -spsi * e_n + cpsi * e_e

    coarse_x = np.clip(e_x_b / 10.0, -3.0, 3.0)
    coarse_y = np.clip(e_y_b / 10.0, -3.0, 3.0)
    coarse_psi = np.clip(e_psi / (np.pi / 4.0), -4.0, 4.0)

    fine_x = np.tanh(e_x_b / 1.0)
    fine_y = np.tanh(e_y_b / 1.0)
    fine_psi = np.tanh(e_psi / np.deg2rad(5.0))

    vel_u = np.clip(nu_est[..., 0] / 1.5, -4.0, 4.0)
    vel_v = np.clip(nu_est[..., 1] / 1.0, -4.0, 4.0)
    vel_r = np.clip(nu_est[..., 2] / 0.1, -4.0, 4.0)

    n_norm = np.asarray(n_prop, dtype=np.float64) / np.asarray(n_max, dtype=np.float64)
    prev_act = np.asarray(prev_action, dtype=np.float64)

    parts = [
        np.stack(
            [coarse_x, coarse_y, coarse_psi, fine_x, fine_y, fine_psi, vel_u, vel_v, vel_r],
            axis=-1,
        ),
    ]
    if include_ref_vel:
        if nu_ref is None:
            ref_vel_feat = np.zeros((*eta_est.shape[:-1], 3), dtype=np.float64)
        else:
            nr = np.asarray(nu_ref, dtype=np.float64)
            ref_vel_feat = np.stack(
                [
                    np.clip(nr[..., 0] / 1.5, -4.0, 4.0),
                    np.clip(nr[..., 1] / 1.0, -4.0, 4.0),
                    np.clip(nr[..., 2] / 0.1, -4.0, 4.0),
                ],
                axis=-1,
            )
        parts.append(ref_vel_feat)
    parts.extend([n_norm, prev_act])
    if include_bias:
        if bias_body_est is None:
            bias_feat = np.zeros((*eta_est.shape[:-1], 3), dtype=np.float64)
        else:
            bias_feat = np.clip(np.asarray(bias_body_est, dtype=np.float64) / BIAS_OBS_SCALE, -3.0, 3.0)
        parts.append(bias_feat)

    return np.concatenate(parts, axis=-1).astype(np.float32)
