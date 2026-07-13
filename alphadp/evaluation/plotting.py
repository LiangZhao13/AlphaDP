# -*- coding: utf-8 -*-
"""Basic plotting for single-target evaluation."""

import numpy as np
import matplotlib.pyplot as plt


def plot_single_target(history):
    eta = np.array(history["eta"])
    eta_ref = np.array(history["eta_ref"])
    t = np.array(history["t"])

    fig1, ax1 = plt.subplots(figsize=(6, 5))
    ax1.plot(eta[:, 0], eta[:, 1], label="Vessel trajectory")
    ax1.scatter([eta_ref[-1, 0]], [eta_ref[-1, 1]], marker="x", s=80, label="Target")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.axis("equal")
    ax1.grid(True)
    ax1.legend()
    ax1.set_title("Single-target DP trajectory")

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.plot(t, history["pos_err"], label="Position error")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Position error (m)")
    ax2.grid(True)
    ax2.legend()

    fig3, ax3 = plt.subplots(figsize=(7, 4))
    ax3.plot(t, history["yaw_err_deg"], label="Heading error")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Heading error (deg)")
    ax3.grid(True)
    ax3.legend()

    fig4, ax4 = plt.subplots(figsize=(7, 4))
    n_prop = np.array(history["n_prop"])
    for i in range(n_prop.shape[1]):
        ax4.plot(t, n_prop[:, i], label=f"n{i+1}")
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("RPM")
    ax4.grid(True)
    ax4.legend(ncol=3)
    return fig1, fig2, fig3, fig4
