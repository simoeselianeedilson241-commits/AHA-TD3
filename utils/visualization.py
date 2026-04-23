"""
Plotting helpers for trajectories and ablation figures.

Reproduces the figure styles used in the manuscript (Fig. 3 landing
trajectories, Fig. 4 nominal landing time histories). These are minimal
matplotlib helpers — they don't try to exactly reproduce typeset figures.
"""
from __future__ import annotations
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

try:
    import matplotlib.pyplot as plt
    _MPL = True
except Exception:
    _MPL = False


def _require_mpl():
    if not _MPL:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install it with `pip install matplotlib`."
        )


# -------------------------------------------------------------------
# Trajectory rollout (saved during evaluate -> here just plots it)
# -------------------------------------------------------------------
def plot_trajectory_3d(
    traj: np.ndarray,
    label: str = "trajectory",
    ax=None,
    color: Optional[str] = None,
):
    """Plot a single landing trajectory in 3D. `traj` is (T, 3) in metres."""
    _require_mpl()
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    if ax is None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label=label, color=color)
    ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], marker="*", s=60,
               color=color or "k")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("altitude (m)")
    ax.legend()
    return ax


def plot_trajectories_3d(
    trajectories: Dict[str, np.ndarray],
    title: str = "Landing trajectories",
    out_path: Optional[str] = None,
):
    """Compare multiple algorithms' trajectories (Fig. 3)."""
    _require_mpl()
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    colors = plt.cm.viridis(np.linspace(0, 1, len(trajectories)))
    for (label, traj), c in zip(trajectories.items(), colors):
        plot_trajectory_3d(traj, label=label, ax=ax, color=c)
    ax.set_title(title)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig


# -------------------------------------------------------------------
# Time histories (Fig. 4)
# -------------------------------------------------------------------
def plot_time_histories(
    time_s: np.ndarray,
    altitude: np.ndarray,
    horizontal_pos: np.ndarray,   # (T, 2)
    velocity: np.ndarray,         # (T, 3)
    thrust_N: np.ndarray,
    gimbal_deg: np.ndarray,       # (T, 2)
    out_path: Optional[str] = None,
):
    _require_mpl()
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    axs[0, 0].plot(time_s, altitude); axs[0, 0].set_ylabel("Altitude (m)")
    axs[0, 1].plot(time_s, horizontal_pos[:, 0], label="x")
    axs[0, 1].plot(time_s, horizontal_pos[:, 1], label="y")
    axs[0, 1].set_ylabel("Horizontal pos (m)"); axs[0, 1].legend()
    axs[1, 0].plot(time_s, velocity[:, 0], label="vx")
    axs[1, 0].plot(time_s, velocity[:, 1], label="vy")
    axs[1, 0].plot(time_s, velocity[:, 2], label="vz")
    axs[1, 0].set_ylabel("Velocity (m/s)"); axs[1, 0].legend()
    axs[1, 1].plot(time_s, np.linalg.norm(velocity, axis=1))
    axs[1, 1].set_ylabel("|v| (m/s)")
    axs[2, 0].plot(time_s, thrust_N / 1e3)
    axs[2, 0].set_ylabel("Thrust (kN)"); axs[2, 0].set_xlabel("t (s)")
    axs[2, 1].plot(time_s, gimbal_deg[:, 0], label="pitch")
    axs[2, 1].plot(time_s, gimbal_deg[:, 1], label="yaw")
    axs[2, 1].set_ylabel("Gimbal (deg)"); axs[2, 1].legend(); axs[2, 1].set_xlabel("t (s)")
    fig.suptitle("Nominal landing time histories")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig


# -------------------------------------------------------------------
# Ablation bar chart
# -------------------------------------------------------------------
def plot_ablation_bars(
    results: Sequence[dict], metric: str = "success_rate",
    ylabel: str = "Success rate (%)", out_path: Optional[str] = None,
):
    _require_mpl()
    names = [r["variant"] for r in results]
    values = [r[metric] for r in results]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, values)
    ax.set_ylabel(ylabel)
    ax.set_xticklabels(names, rotation=20, ha="right")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig
