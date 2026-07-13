# -*- coding: utf-8 -*-
"""Utility functions for the AlphaDP testbed."""

import numpy as np
import scipy.linalg


def ssa(angle, unit="rad"):
    """Map an angle to [-pi, pi) or [-180, 180)."""
    if unit == "rad":
        return (angle + np.pi) % (2 * np.pi) - np.pi
    if unit == "deg":
        return (angle + 180) % 360 - 180
    raise ValueError("unit must be 'rad' or 'deg'")


def Rzyx(phi, theta, psi):
    """Euler angle rotation matrix using the z-y-x convention."""
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)
    return np.array([
        [cpsi * cth, -spsi * cphi + cpsi * sth * sphi, spsi * sphi + cpsi * cphi * sth],
        [spsi * cth,  cpsi * cphi + sphi * sth * spsi, -cpsi * sphi + sth * spsi * cphi],
        [-sth,        cth * sphi,                       cth * cphi]
    ], dtype=np.float64)


def invQR(A):
    """Compute inverse using QR decomposition with pivoting."""
    n = A.shape[0]
    if np.linalg.matrix_rank(A) < n:
        raise ValueError("The matrix is near-singular and not invertible.")
    Q, R, p_indices = scipy.linalg.qr(A, pivoting=True)
    P = np.eye(n)[:, p_indices]
    temp = scipy.linalg.solve_triangular(R, Q.T)
    return P @ temp


def deg2rad_list(values):
    """Convert [x, y, psi_deg] to [x, y, psi_rad]."""
    arr = np.array(values, dtype=np.float64)
    if arr.size >= 3:
        arr[2] = np.deg2rad(arr[2])
    return arr
