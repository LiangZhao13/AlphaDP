"""Publication-quality diagnostic plotting for AlphaDP training and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

SHIP_FACECOLORS = [
    "#FFF2CC",
    "#D9EAD3",
    "#D9E1F2",
    "#F4CCCC",
    "#D9D2E9",
    "#CFE2F3",
    "#EAD1DC",
]


def _apply_style() -> None:
    """Apply large pure-black Arial sans-serif typography with LaTeX math font."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "cm",
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.edgecolor": "black",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "legend.labelcolor": "black",
            "font.size": 19,
            "axes.titlesize": 24,
            "axes.labelsize": 21,
            "xtick.labelsize": 19,
            "ytick.labelsize": 19,
            "legend.fontsize": 16.5,
            "axes.linewidth": 1.8,
            "xtick.major.width": 1.5,
            "ytick.major.width": 1.5,
            "xtick.major.size": 7.0,
            "ytick.major.size": 7.0,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "black",
        }
    )


def _set_ylim_with_legend_headroom(
    ax: plt.Axes,
    y_arrays: Sequence[np.ndarray],
    top_frac: float = 0.34,
    bot_frac: float = 0.08,
) -> None:
    """Set y-limits with dedicated top whitespace so large legends never obscure curves."""
    vals = [np.asarray(a, dtype=np.float64).ravel() for a in y_arrays if len(a) > 0]
    if not vals:
        return
    stacked = np.concatenate(vals)
    finite = stacked[np.isfinite(stacked)]
    if finite.size == 0:
        return
    y_min = float(finite.min())
    y_max = float(finite.max())
    span = max(y_max - y_min, 1e-6)
    ax.set_ylim(y_min - bot_frac * span, y_max + top_frac * span)


def _draw_ship(
    ax: plt.Axes,
    east: float,
    north: float,
    heading_rad: float,
    L: float = 2.4,
    W: float = 1.2,
    facecolor: str = "white",
    edgecolor: str = "black",
    alpha: float = 0.65,
    zorder: int = 5,
) -> None:
    """Draw a simplified vessel polygon on an East-North plot."""
    boat_local = np.array(
        [
            [-0.5 * W, -0.45 * L],
            [0.5 * W, -0.45 * L],
            [0.5 * W, 0.10 * L],
            [0.22 * W, 0.28 * L],
            [0.0, 0.50 * L],
            [-0.22 * W, 0.28 * L],
            [-0.5 * W, 0.10 * L],
        ]
    )
    forward_vec = np.array([np.sin(heading_rad), np.cos(heading_rad)])
    right_vec = np.array([np.cos(heading_rad), -np.sin(heading_rad)])
    center = np.array([east, north])
    boat_global = np.array([center + side * right_vec + fwd * forward_vec for side, fwd in boat_local])

    ax.add_patch(
        Polygon(
            boat_global,
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.5,
            alpha=alpha,
            zorder=zorder,
        )
    )
    stern = center - 0.30 * L * forward_vec
    bow = center + 0.45 * L * forward_vec
    ax.plot([stern[0], bow[0]], [stern[1], bow[1]], color=edgecolor, linewidth=1.3, zorder=zorder + 1)


def plot_training_curves(
    train_df: pd.DataFrame | str | Path,
    eval_df: pd.DataFrame | str | Path | None = None,
    save_path: str | Path | None = None,
    title: str = "AlphaDP Training Convergence",
    show: bool = False,
) -> plt.Figure:
    """Plot training episode reward and periodic 4-corner evaluation metrics."""
    _apply_style()
    tdf = pd.read_csv(train_df) if isinstance(train_df, (str, Path)) else train_df
    edf = pd.read_csv(eval_df) if isinstance(eval_df, (str, Path)) else eval_df

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8))

    ax1 = axes[0]
    if len(tdf) > 0 and "train_ep_rew" in tdf.columns:
        valid = tdf["train_ep_rew"].notna()
        if valid.any():
            ax1.plot(
                tdf.loc[valid, "global_step"],
                tdf.loc[valid, "train_ep_rew"],
                color="#1F77B4",
                linewidth=2.4,
                alpha=0.90,
                label="Train Reward (left)",
            )
    ax1.set_xlabel("Control Steps (0.5 s/step)", color="black")
    ax1.set_ylabel("Train Episode Reward", color="black")
    ax1.tick_params(axis="both", colors="black")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.set_title(f"{title} — Reward", color="black", pad=12)

    if edf is not None and len(edf) > 0:
        ax1_r = ax1.twinx()
        ax1_r.plot(
            edf["global_step"],
            edf["eval_reward"],
            color="#D62728",
            marker="o",
            markersize=6.5,
            linewidth=2.5,
            label="Eval Reward (right)",
        )
        ax1_r.set_ylabel("4-Corner Eval Reward", color="black")
        ax1_r.tick_params(axis="y", colors="black")
        l1, lb1 = ax1.get_legend_handles_labels()
        l2, lb2 = ax1_r.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="lower right", ncol=1, fontsize=15.5, frameon=True)
    else:
        ax1.legend(loc="lower right", ncol=1, fontsize=15.5, frameon=True)

    ax2 = axes[1]
    if edf is not None and len(edf) > 0:
        ax2.plot(
            edf["global_step"],
            edf["mean_pos_err_m"],
            color="#2CA02C",
            marker="s",
            markersize=6.5,
            linewidth=2.5,
            label=r"Pos Error $e_p$ (left)",
        )
        ax2.set_ylabel(r"Mean Position Error $e_p$ (m)", color="black")
        ax2.tick_params(axis="both", colors="black")

        ax2_r = ax2.twinx()
        ax2_r.plot(
            edf["global_step"],
            edf["mean_yaw_err_deg"],
            color="#9467BD",
            marker="^",
            markersize=6.5,
            linewidth=2.5,
            linestyle="--",
            label=r"Yaw Error $e_\psi$ (right)",
        )
        ax2_r.set_ylabel(r"Mean Yaw Error $e_\psi$ (deg)", color="black")
        ax2_r.tick_params(axis="y", colors="black")
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=1, fontsize=15.5, frameon=True)

    ax2.set_xlabel("Control Steps (0.5 s/step)", color="black")
    ax2.tick_params(axis="x", colors="black")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.set_title(f"{title} — Tracking Errors", color="black", pad=12)
    fig.tight_layout(w_pad=2.2)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_trajectory(
    df: pd.DataFrame,
    save_dir: str | Path | None = None,
    title: str = "DP Vessel Trajectory",
    slug: str = "eval",
    show: bool = False,
) -> tuple[plt.Figure, list[Path]]:
    """Plot East-North vessel trajectory with vessel polygons and environmental info."""
    _apply_style()
    north = df["x_true_m"].to_numpy()
    east = df["y_true_m"].to_numpy()
    psi = df["psi_true_rad"].to_numpy()

    tx_col = "x_sp_m" if "x_sp_m" in df.columns else "x_ref_m"
    ty_col = "y_sp_m" if "y_sp_m" in df.columns else "y_ref_m"
    tp_col = "psi_sp_deg" if "psi_sp_deg" in df.columns else "psi_ref_deg"
    target_df = (
        df[["segment_id", tx_col, ty_col, tp_col]]
        .drop_duplicates(subset=["segment_id"], keep="first")
        .sort_values("segment_id")
    )
    target_north = target_df[tx_col].to_numpy()
    target_east = target_df[ty_col].to_numpy()

    span = max(
        float(np.ptp(np.concatenate([east, target_east]))),
        float(np.ptp(np.concatenate([north, target_north]))),
        4.0,
    )
    ship_L = np.clip(0.20 * span, 1.4, 3.0)
    ship_W = 0.50 * ship_L

    ship_indices = [0]
    if len(target_df) == 1:
        for frac in (0.25, 0.50, 0.75):
            ship_indices.append(int(frac * (len(df) - 1)))
    else:
        ship_indices.extend(df.groupby("segment_id", sort=True).tail(1).index.tolist())
    ship_indices = sorted(dict.fromkeys(ship_indices))

    fig, ax = plt.subplots(figsize=(8.6, 8.6))
    ax.plot(east, north, linewidth=2.9, color="#D62728", label="True LF trajectory", zorder=2)
    if "x_meas_m" in df.columns:
        ax.plot(
            df["y_meas_m"].to_numpy(),
            df["x_meas_m"].to_numpy(),
            linewidth=1.1,
            color="#7F7F7F",
            alpha=0.50,
            label="Raw sensor (wave)",
            zorder=1,
        )
    ax.plot(
        target_east,
        target_north,
        linewidth=2.1,
        linestyle="--",
        marker="o",
        markersize=7.5,
        color="#1F77B4",
        label="Target sequence",
        zorder=1,
    )
    ax.scatter([east[0]], [north[0]], s=140, marker="o", color="#2CA02C", label="Start", zorder=4)
    ax.scatter(
        target_east,
        target_north,
        s=340,
        marker="*",
        color="#FFBF00",
        edgecolor="black",
        linewidth=0.9,
        label="Target(s)",
        zorder=4,
    )

    for k, idx in enumerate(ship_indices):
        _draw_ship(
            ax,
            float(east[idx]),
            float(north[idx]),
            float(psi[idx]),
            L=ship_L,
            W=ship_W,
            facecolor=SHIP_FACECOLORS[k % len(SHIP_FACECOLORS)],
            edgecolor="black",
            zorder=6,
        )

    ax.set_title(title, color="black", pad=12)
    ax.set_xlabel(r"East Position $E$ (m)", color="black")
    ax.set_ylabel(r"North Position $N$ (m)", color="black")
    ax.tick_params(axis="both", colors="black")
    ax.grid(True, linestyle="--", linewidth=0.9, alpha=0.45)
    ax.set_aspect("equal", adjustable="box")

    all_e = np.concatenate([east, target_east])
    all_n = np.concatenate([north, target_north])
    e_min, e_max = float(all_e.min()) - 0.85 * ship_L, float(all_e.max()) + 0.85 * ship_L
    n_min, n_max = float(all_n.min()) - 0.90 * ship_L, float(all_n.max()) + 0.85 * ship_L
    data_h = max(n_max - n_min, 4.0)
    data_w = max(e_max - e_min, 4.0)
    env_notes = []
    if "wind_speed_mps" in df.columns and df["wind_speed_mps"].mean() > 0.05:
        env_notes.append(
            rf"Wind: $V_w = {df['wind_speed_mps'].mean():.1f}$ m/s, $\beta_w = {df['wind_dir_deg'].mean():.0f}^\circ$"
        )
    if "wave_hs_m" in df.columns and df["wave_hs_m"].mean() > 0.05:
        env_notes.append(
            rf"Wave: $H_s = {df['wave_hs_m'].mean():.1f}$ m, $\beta_{{\mathrm{{wave}}}} = {df['wave_dir_deg'].mean():.0f}^\circ$"
        )
    if "current_speed_mps" in df.columns and df["current_speed_mps"].mean() > 0.01:
        env_notes.append(
            rf"Current: $V_c = {df['current_speed_mps'].mean():.2f}$ m/s, $\beta_c = {df['current_dir_deg'].mean():.0f}^\circ$"
        )

    top_pad = 0.28 * data_h if env_notes else 0.08 * data_h
    bot_pad = 0.08 * data_h
    side_pad = 0.06 * data_w
    y_lo, y_hi = n_min - bot_pad, n_max + top_pad
    x_lo, x_hi = e_min - side_pad, e_max + side_pad
    box_span = max(x_hi - x_lo, y_hi - y_lo)
    x_mid = 0.5 * (x_lo + x_hi)
    y_mid = 0.5 * (y_lo + y_hi)
    ax.set_xlim(x_mid - 0.5 * box_span, x_mid + 0.5 * box_span)
    ax.set_ylim(y_mid - 0.5 * box_span, y_mid + 0.5 * box_span)

    if env_notes:
        ax.text(
            0.025,
            0.975,
            "\n".join(env_notes),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=15.5,
            color="black",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.95, edgecolor="black", linewidth=1.3),
            zorder=10,
        )

    leg_loc = "lower right" if len(target_df) == 1 else "center"
    ax.legend(loc=leg_loc, frameon=True, fontsize=15.0)
    fig.tight_layout()

    saved: list[Path] = []
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ext, dpi in (("png", 180), ("svg", 300)):
            p = out / f"trajectory_{slug}.{ext}"
            fig.savefig(p, format=ext, dpi=dpi, bbox_inches="tight")
            saved.append(p)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, saved


def _format_thruster_label(idx: int, thruster_config=None) -> str:
    """Build concise legend label for thruster `idx` (0-based), handling tunnel/main/azimuth."""
    if thruster_config is None or idx >= len(thruster_config.types):
        return f"Thruster {idx + 1}"
    t_val = thruster_config.types[idx]
    n_lim = thruster_config.n_max[idx] if idx < len(thruster_config.n_max) else None
    lim_str = rf"$\pm{n_lim:.0f}$" if n_lim is not None else ""
    if isinstance(t_val, str) and t_val.upper() == "T":
        return f"T{idx + 1} ({lim_str})" if lim_str else f"T{idx + 1}"
    if isinstance(t_val, str) and t_val.upper() == "M":
        return f"M{idx + 1} ({lim_str})" if lim_str else f"M{idx + 1}"
    try:
        ang_deg = float(np.rad2deg(float(t_val)))
        return rf"A{idx + 1} (${ang_deg:+.0f}^\circ$, {lim_str})" if lim_str else rf"A{idx + 1} (${ang_deg:+.0f}^\circ$)"
    except (TypeError, ValueError):
        return f"U{idx + 1} ({lim_str})" if lim_str else f"U{idx + 1}"


def plot_tracking_and_thrusters(
    df: pd.DataFrame,
    save_dir: str | Path | None = None,
    title: str = "Tracking & Thruster Commands",
    thruster_config=None,
    show: bool = False,
) -> tuple[plt.Figure, list[Path]]:
    """3-panel plot: N/E tracking, Heading/Pos error, and all thruster RPMs."""
    _apply_style()
    t = df["time_s"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 13.8), sharex=True)

    # Panel 0: Position tracking
    axes[0].plot(t, df["x_true_m"], color="#1F77B4", linewidth=2.4, label=r"North $N$")
    axes[0].plot(t, df["x_ref_m"], color="#1F77B4", linestyle="--", linewidth=1.9, label=r"Smooth $N_d$")
    axes[0].plot(t, df["y_true_m"], color="#D62728", linewidth=2.4, label=r"East $E$")
    axes[0].plot(t, df["y_ref_m"], color="#D62728", linestyle="--", linewidth=1.9, label=r"Smooth $E_d$")
    pos_arrays = [df["x_true_m"], df["x_ref_m"], df["y_true_m"], df["y_ref_m"]]
    if "x_sp_m" in df.columns and "y_sp_m" in df.columns:
        axes[0].plot(t, df["x_sp_m"], color="#1F77B4", linestyle=":", linewidth=1.2, alpha=0.55)
        axes[0].plot(t, df["y_sp_m"], color="#D62728", linestyle=":", linewidth=1.2, alpha=0.55)
        pos_arrays.extend([df["x_sp_m"], df["y_sp_m"]])
    axes[0].set_ylabel("Position (m)", color="black")
    axes[0].set_title(title, color="black", pad=12)
    axes[0].tick_params(axis="both", colors="black")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    _set_ylim_with_legend_headroom(axes[0], pos_arrays, top_frac=0.42, bot_frac=0.08)
    axes[0].legend(loc="upper center", ncol=2, fontsize=16.5, frameon=True)

    # Panel 1: Heading & position error
    axes[1].plot(t, df["psi_true_deg"], color="#2CA02C", linewidth=2.4, label=r"$\psi_{\mathrm{true}}$ (left)")
    axes[1].plot(t, df["psi_ref_deg"], color="#2CA02C", linestyle="--", linewidth=1.9, label=r"$\psi_d$ (left)")
    psi_arrays = [df["psi_true_deg"], df["psi_ref_deg"]]
    if "psi_sp_deg" in df.columns:
        axes[1].plot(t, df["psi_sp_deg"], color="#2CA02C", linestyle=":", linewidth=1.2, alpha=0.55)
        psi_arrays.append(df["psi_sp_deg"])
    axes[1].set_ylabel(r"Heading $\psi$ (deg)", color="black")
    axes[1].tick_params(axis="both", colors="black")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    _set_ylim_with_legend_headroom(axes[1], psi_arrays, top_frac=0.34, bot_frac=0.08)

    ax1_r = axes[1].twinx()
    ax1_r.plot(t, df["pos_err_true_m"], color="#9467BD", linewidth=2.1, alpha=0.90, label=r"$e_p$ (right)")
    ax1_r.set_ylabel(r"Position Error $e_p$ (m)", color="black")
    ax1_r.tick_params(axis="y", colors="black")
    _set_ylim_with_legend_headroom(ax1_r, [df["pos_err_true_m"]], top_frac=0.34, bot_frac=0.08)
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, loc="upper center", ncol=3, fontsize=16.0, frameon=True)

    # Panel 2: Dynamic thruster RPMs (works for any thruster count m)
    thr_cols = sorted(
        (c for c in df.columns if c.startswith("n_actual_") and c.endswith("_rpm")),
        key=lambda c: int(c.split("_")[2]),
    )
    thr_arrays = []
    for col in thr_cols:
        idx = int(col.split("_")[2]) - 1
        lbl = _format_thruster_label(idx, thruster_config)
        axes[2].plot(t, df[col], linewidth=1.9, label=lbl)
        thr_arrays.append(df[col])
    axes[2].set_xlabel(r"Time $t$ (s)", color="black")
    axes[2].set_ylabel(r"Thruster Speed $n$ (RPM)", color="black")
    axes[2].tick_params(axis="both", colors="black")
    axes[2].grid(True, linestyle="--", alpha=0.45)
    n_thr = len(thr_cols)
    ncol = min(3 if n_thr >= 5 else 2, max(1, n_thr))
    _set_ylim_with_legend_headroom(axes[2], thr_arrays, top_frac=0.42 if n_thr > 2 else 0.30, bot_frac=0.08)
    axes[2].legend(loc="upper center", ncol=ncol, fontsize=15.0, frameon=True)
    fig.tight_layout(h_pad=1.6)

    saved: list[Path] = []
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "tracking_and_thrusters.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        saved.append(p)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, saved


def plot_ekf_diagnostics(
    df: pd.DataFrame,
    save_dir: str | Path | None = None,
    title: str = "EKF Wave Filtering & Environmental Bias Estimation",
    show: bool = False,
) -> tuple[plt.Figure, list[Path]]:
    """3-panel EKF observer diagnostics: pose, velocity, and body-frame bias."""
    _apply_style()
    t = df["time_s"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 13.4), sharex=True)

    # Panel 0: North pose wave filtering
    axes[0].plot(t, df["x_meas_m"], color="#A6A6A6", linewidth=1.3, label=r"Raw GNSS $N$")
    axes[0].plot(t, df["x_true_m"], color="#1F77B4", linewidth=2.4, label=r"True LF $N$")
    axes[0].plot(t, df["x_ekf_m"], color="#D62728", linestyle="--", linewidth=2.1, label=r"EKF LF $\hat{N}$")
    axes[0].set_ylabel(r"North Position $N$ (m)", color="black")
    axes[0].set_title(title, color="black", pad=12)
    axes[0].tick_params(axis="both", colors="black")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    _set_ylim_with_legend_headroom(
        axes[0], [df["x_meas_m"], df["x_true_m"], df["x_ekf_m"]], top_frac=0.32, bot_frac=0.08
    )
    axes[0].legend(loc="upper center", ncol=3, fontsize=16.0, frameon=True)

    # Panel 1: Velocities
    axes[1].plot(t, df["u_true_mps"], color="#1F77B4", linewidth=2.2, label=r"$u_{\mathrm{true}}$")
    axes[1].plot(t, df["u_ekf_mps"], color="#1F77B4", linestyle="--", linewidth=2.0, label=r"$\hat{u}_{\mathrm{EKF}}$")
    axes[1].plot(t, df["v_true_mps"], color="#D62728", linewidth=2.2, label=r"$v_{\mathrm{true}}$")
    axes[1].plot(t, df["v_ekf_mps"], color="#D62728", linestyle="--", linewidth=2.0, label=r"$\hat{v}_{\mathrm{EKF}}$")
    axes[1].set_ylabel("Velocity (m/s)", color="black")
    axes[1].tick_params(axis="both", colors="black")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    _set_ylim_with_legend_headroom(
        axes[1], [df["u_true_mps"], df["u_ekf_mps"], df["v_true_mps"], df["v_ekf_mps"]], top_frac=0.32, bot_frac=0.08
    )
    axes[1].legend(loc="upper center", ncol=4, fontsize=16.5, frameon=True)

    # Panel 2: Body-frame environmental bias force (kN)
    b_true_x = df["tau_env_true_x_N"] / 1e3
    b_ekf_x = df["bias_ekf_x_N"] / 1e3
    b_true_y = df["tau_env_true_y_N"] / 1e3
    b_ekf_y = df["bias_ekf_y_N"] / 1e3
    axes[2].plot(t, b_true_x, color="#1F77B4", linewidth=2.1, alpha=0.85, label=r"True $\tau_{\mathrm{env},x}$")
    axes[2].plot(t, b_ekf_x, color="#1F77B4", linestyle="--", linewidth=2.2, label=r"EKF $\hat{b}_x$")
    axes[2].plot(t, b_true_y, color="#D62728", linewidth=2.1, alpha=0.85, label=r"True $\tau_{\mathrm{env},y}$")
    axes[2].plot(t, b_ekf_y, color="#D62728", linestyle="--", linewidth=2.2, label=r"EKF $\hat{b}_y$")
    axes[2].set_xlabel(r"Time $t$ (s)", color="black")
    axes[2].set_ylabel("Body Force (kN)", color="black")
    axes[2].tick_params(axis="both", colors="black")
    axes[2].grid(True, linestyle="--", alpha=0.45)
    _set_ylim_with_legend_headroom(
        axes[2], [b_true_x, b_ekf_x, b_true_y, b_ekf_y], top_frac=0.42, bot_frac=0.08
    )
    axes[2].legend(loc="upper center", ncol=2, fontsize=16.0, frameon=True)
    fig.tight_layout(h_pad=1.6)

    saved: list[Path] = []
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "ekf_diagnostics.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        saved.append(p)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, saved


def plot_disturbances(
    df: pd.DataFrame,
    save_dir: str | Path | None = None,
    title: str = "Environmental Disturbances (Wind / Wave Drift / Current)",
    show: bool = False,
) -> tuple[plt.Figure, list[Path]]:
    """3-panel breakdown of body-frame Wind, Wave Drift, and Current loads."""
    _apply_style()
    t = df["time_s"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 13.2), sharex=True)

    specs = [
        ("x_N", 1e3, r"Surge Force $\tau_x$ (kN)"),
        ("y_N", 1e3, r"Sway Force $\tau_y$ (kN)"),
        ("n_Nm", 1e3, r"Yaw Moment $\tau_\psi$ (kN$\cdot$m)"),
    ]
    for ax, (suffix, scale, ylabel) in zip(axes, specs):
        w = df[f"tau_wind_{suffix}"] / scale
        wv = df[f"tau_wave2_{suffix}"] / scale
        cu = df[f"tau_curr_eq_{suffix}"] / scale
        tot = df[f"tau_env_true_{suffix}"] / scale
        ax.plot(t, w, color="#1F77B4", linewidth=2.1, label="Wind")
        ax.plot(t, wv, color="#2CA02C", linewidth=2.1, label="Wave drift")
        ax.plot(t, cu, color="#FF7F0E", linewidth=2.1, label=r"Current ($\tau_{c,\mathrm{eq}}$)")
        ax.plot(t, tot, color="#D62728", linestyle="--", linewidth=2.2, label="Total load")
        ax.set_ylabel(ylabel, color="black")
        ax.tick_params(axis="both", colors="black")
        ax.grid(True, linestyle="--", alpha=0.45)
        _set_ylim_with_legend_headroom(ax, [w, wv, cu, tot], top_frac=0.42, bot_frac=0.08)
        ax.legend(loc="upper center", ncol=2, fontsize=16.0, frameon=True)

    axes[0].set_title(title, color="black", pad=12)
    axes[-1].set_xlabel(r"Time $t$ (s)", color="black")
    fig.tight_layout(h_pad=1.6)

    saved: list[Path] = []
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "disturbances.png"
        fig.savefig(p, dpi=180, bbox_inches="tight")
        saved.append(p)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, saved


def plot_eval_report(
    df: pd.DataFrame,
    save_dir: str | Path | None = None,
    title: str = "AlphaDP Evaluation",
    slug: str = "eval",
    thruster_config=None,
    show: bool = False,
) -> list[Path]:
    """Generate and optionally save the full suite of evaluation plots."""
    saved: list[Path] = []
    _, p1 = plot_trajectory(df, save_dir=save_dir, title=title, slug=slug, show=show)
    _, p2 = plot_tracking_and_thrusters(
        df,
        save_dir=save_dir,
        title=f"{title} — Tracking & Thrusters",
        thruster_config=thruster_config,
        show=show,
    )
    _, p3 = plot_ekf_diagnostics(df, save_dir=save_dir, title=f"{title} — EKF Observer", show=show)
    _, p4 = plot_disturbances(df, save_dir=save_dir, title=f"{title} — Wind / Wave / Current", show=show)
    saved.extend(p1 + p2 + p3 + p4)
    return saved


def animate_trajectory(
    df: pd.DataFrame,
    save_dir: str | Path | None = None,
    title: str = "AlphaDP Trajectory Animation",
    slug: str = "eval",
    fps: int = 12,
    max_frames: int = 90,
    show: bool = False,
) -> list[Path]:
    """Save a smooth GIF trajectory animation of the vessel tracking its targets."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    _apply_style()
    north = df["x_true_m"].to_numpy()
    east = df["y_true_m"].to_numpy()
    psi = df["psi_true_rad"].to_numpy()
    t = df["time_s"].to_numpy()
    target_df = df.groupby("segment_id", sort=True).last()[["x_ref_m", "y_ref_m"]]
    t_north = target_df["x_ref_m"].to_numpy()
    t_east = target_df["y_ref_m"].to_numpy()

    span = max(float(np.max(north) - np.min(north)), float(np.max(east) - np.min(east)), 4.0)
    ship_L = np.clip(0.18 * span, 0.9, 2.2)
    ship_W = 0.45 * ship_L

    all_e = np.concatenate([east, t_east])
    all_n = np.concatenate([north, t_north])
    e_lo, e_hi = float(all_e.min()) - 1.1 * ship_L, float(all_e.max()) + 1.1 * ship_L
    n_lo, n_hi = float(all_n.min()) - 1.1 * ship_L, float(all_n.max()) + 1.3 * ship_L
    box = max(e_hi - e_lo, n_hi - n_lo)
    em, nm = 0.5 * (e_lo + e_hi), 0.5 * (n_lo + n_hi)

    step = max(1, int(np.ceil(len(df) / max(10, int(max_frames)))))
    frame_indices = np.arange(0, len(df), step)
    if frame_indices[-1] != len(df) - 1:
        frame_indices = np.append(frame_indices, len(df) - 1)

    fig, ax = plt.subplots(figsize=(7.6, 7.6))
    ax.plot(t_east, t_north, "--o", color="#1F77B4", linewidth=2.0, markersize=7, label="Targets", zorder=1)
    ax.scatter([east[0]], [north[0]], s=120, color="#2CA02C", label="Start", zorder=3)
    ax.scatter(t_east, t_north, s=260, marker="*", color="#FFBF00", edgecolor="black", linewidth=0.8, zorder=3)
    (trail_line,) = ax.plot([], [], color="#D62728", linewidth=2.6, label="Vessel path", zorder=2)

    boat_local = np.array(
        [
            [-0.5 * ship_W, -0.45 * ship_L],
            [0.5 * ship_W, -0.45 * ship_L],
            [0.5 * ship_W, 0.10 * ship_L],
            [0.22 * ship_W, 0.28 * ship_L],
            [0.0, 0.50 * ship_L],
            [-0.22 * ship_W, 0.28 * ship_L],
            [-0.5 * ship_W, 0.10 * ship_L],
        ]
    )

    def _verts(idx: int) -> np.ndarray:
        fwd = np.array([np.sin(psi[idx]), np.cos(psi[idx])])
        right = np.array([np.cos(psi[idx]), -np.sin(psi[idx])])
        return np.array([east[idx], north[idx]]) + boat_local[:, 0:1] * right + boat_local[:, 1:2] * fwd

    ship_poly = Polygon(_verts(0), closed=True, facecolor="#CFE2F3", edgecolor="black", linewidth=1.6, zorder=5)
    ax.add_patch(ship_poly)
    time_txt = ax.text(
        0.03,
        0.97,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=15.5,
        color="black",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="black", alpha=0.92),
    )

    ax.set_xlim(em - 0.5 * box, em + 0.5 * box)
    ax.set_ylim(nm - 0.5 * box, nm + 0.5 * box)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, color="black", pad=10)
    ax.set_xlabel(r"East Position $E$ (m)", color="black")
    ax.set_ylabel(r"North Position $N$ (m)", color="black")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=14.5, frameon=True)
    fig.tight_layout()

    def _update(frame_i: int):
        idx = int(frame_indices[frame_i])
        trail_line.set_data(east[: idx + 1], north[: idx + 1])
        ship_poly.set_xy(_verts(idx))
        err_p = float(df["pos_err_true_m"].iloc[idx])
        time_txt.set_text(rf"$t = {t[idx]:.1f}$ s, $e_p = {err_p:.2f}$ m")
        return trail_line, ship_poly, time_txt

    anim = FuncAnimation(fig, _update, frames=len(frame_indices), interval=int(1000 / max(1, fps)), blit=False)
    saved: list[Path] = []
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        gif_path = out / f"trajectory_{slug}.gif"
        anim.save(gif_path, writer=PillowWriter(fps=fps))
        saved.append(gif_path)
    if show and save_dir is not None:
        # Display static final animation frame or keep notebook clean without huge inline JS
        plt.close(fig)
    elif show:
        plt.show()
    else:
        plt.close(fig)
    return saved


def plot_controller_comparison(
    results: dict[str, object],
    save_dir: str | Path | None = None,
    title: str = "Controller Comparison (DRL vs PID vs MPC)",
    filename: str = "controller_comparison.png",
    show: bool = False,
) -> tuple[plt.Figure, list[Path]]:
    """Overlay trajectory, position error, and heading error across multiple EvalResults."""
    _apply_style()
    colors = ["#D62728", "#1F77B4", "#2CA02C", "#9467BD", "#FF7F0E", "#8C564B"]
    linestyles = ["-", "--", "-.", ":", "-", "--"]

    fig = plt.figure(figsize=(15.5, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35], wspace=0.28, hspace=0.34)
    ax_traj = fig.add_subplot(gs[:, 0])
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_yaw = fig.add_subplot(gs[1, 1], sharex=ax_pos)

    all_e, all_n, pos_arrays, yaw_arrays = [], [], [], []
    first_df = None
    for k, (label, res) in enumerate(results.items()):
        df = res.signals if hasattr(res, "signals") else res
        if first_df is None:
            first_df = df
        col = colors[k % len(colors)]
        ls = linestyles[k % len(linestyles)]
        e = df["y_true_m"].to_numpy()
        n = df["x_true_m"].to_numpy()
        t = df["time_s"].to_numpy()
        ep = df["pos_err_true_m"].to_numpy()
        ey = df["yaw_err_true_deg"].to_numpy()

        ax_traj.plot(e, n, color=col, linestyle=ls, linewidth=2.5, label=label, zorder=3 + k)
        ax_pos.plot(t, ep, color=col, linestyle=ls, linewidth=2.2, label=label)
        ax_yaw.plot(t, ey, color=col, linestyle=ls, linewidth=2.2, label=label)
        all_e.append(e)
        all_n.append(n)
        pos_arrays.append(ep)
        yaw_arrays.append(ey)

    if first_df is not None:
        tx_col = "x_sp_m" if "x_sp_m" in first_df.columns else "x_ref_m"
        ty_col = "y_sp_m" if "y_sp_m" in first_df.columns else "y_ref_m"
        tdf = first_df.groupby("segment_id", sort=True).last()[[tx_col, ty_col]]
        te = tdf[ty_col].to_numpy()
        tn = tdf[tx_col].to_numpy()
        ax_traj.plot(te, tn, "k--", linewidth=1.6, alpha=0.7, label="Target", zorder=1)
        ax_traj.scatter(te, tn, s=260, marker="*", color="#FFBF00", edgecolor="black", linewidth=0.9, zorder=2)
        all_e.append(te)
        all_n.append(tn)

    e_cat = np.concatenate(all_e)
    n_cat = np.concatenate(all_n)
    span = max(float(e_cat.max() - e_cat.min()), float(n_cat.max() - n_cat.min()), 4.0)
    em = 0.5 * float(e_cat.max() + e_cat.min())
    nm = 0.5 * float(n_cat.max() + n_cat.min())
    half = 0.58 * span
    ax_traj.set_xlim(em - half, em + half)
    ax_traj.set_ylim(nm - half, nm + half + 0.16 * span)
    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.set_title("Trajectory Comparison", color="black", pad=10)
    ax_traj.set_xlabel(r"East Position $E$ (m)", color="black")
    ax_traj.set_ylabel(r"North Position $N$ (m)", color="black")
    ax_traj.grid(True, linestyle="--", alpha=0.45)
    ax_traj.legend(loc="upper center", ncol=min(2, len(results) + 1), fontsize=14.5, frameon=True)

    ax_pos.set_title("Position Error", color="black", pad=8)
    ax_pos.set_ylabel(r"$e_p$ (m)", color="black")
    ax_pos.grid(True, linestyle="--", alpha=0.45)
    _set_ylim_with_legend_headroom(ax_pos, pos_arrays, top_frac=0.38, bot_frac=0.05)
    ax_pos.legend(loc="upper center", ncol=min(3, len(results)), fontsize=14.5, frameon=True)

    ax_yaw.set_title("Heading Error", color="black", pad=8)
    ax_yaw.set_xlabel(r"Time $t$ (s)", color="black")
    ax_yaw.set_ylabel(r"$e_\psi$ (deg)", color="black")
    ax_yaw.grid(True, linestyle="--", alpha=0.45)
    _set_ylim_with_legend_headroom(ax_yaw, yaw_arrays, top_frac=0.38, bot_frac=0.05)

    fig.suptitle(title, color="black", fontsize=24, y=0.99)
    fig.subplots_adjust(top=0.88, left=0.07, right=0.98, bottom=0.11)

    saved: list[Path] = []
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / filename
        fig.savefig(p, dpi=180, bbox_inches="tight")
        saved.append(p)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, saved
