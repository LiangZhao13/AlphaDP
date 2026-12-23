"""Marine kinematics math utilities."""

from __future__ import annotations

import numpy as np


def ssa(angle, unit: str = "rad"):
    """Smallest Signed Angle mapping to [-pi, pi) or [-180, 180)."""
    if unit == "rad":
        return (angle + np.pi) % (2.0 * np.pi) - np.pi
    if unit == "deg":
        return (angle + 180.0) % 360.0 - 180.0
    raise ValueError("unit must be 'rad' or 'deg'")


def Rzyx(phi: float, theta: float, psi: float) -> np.ndarray:
    """Euler angle rotation matrix R in SO(3) using zyx convention."""
    cphi = np.cos(phi)
    sphi = np.sin(phi)
    cth = np.cos(theta)
    sth = np.sin(theta)
    cpsi = np.cos(psi)
    spsi = np.sin(psi)

    return np.array(
        [
            [cpsi * cth, -spsi * cphi + cpsi * sth * sphi, spsi * sphi + cpsi * cphi * sth],
            [spsi * cth, cpsi * cphi + sphi * sth * spsi, -cpsi * sphi + sth * spsi * cphi],
            [-sth, cth * sphi, cth * cphi],
        ],
        dtype=np.float64,
    )


def R_yaw(psi) -> np.ndarray:
    """3x3 yaw rotation matrix (scalar -> (3, 3), batched (N,) -> (N, 3, 3))."""
    psi_arr = np.asarray(psi, dtype=np.float64)
    c = np.cos(psi_arr)
    s = np.sin(psi_arr)
    if psi_arr.ndim == 0:
        return np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    R = np.zeros((*psi_arr.shape, 3, 3), dtype=np.float64)
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R
