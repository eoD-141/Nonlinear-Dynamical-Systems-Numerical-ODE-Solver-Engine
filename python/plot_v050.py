#!/usr/bin/env python3
"""Plot the CSV output of examples/swing_up (v0.5).

Usage:  python python/plot_v050.py [out_dir] [--gif-dir DIR]     (default: ./out)
Writes next to the CSV files (GIFs to --gif-dir if given):
  swingup_convergence.png   cost J per iteration (log scale) for every case
  swingup_pendulum.png      theta(t) and u(t) for P1, P2 (box QP) and P2c (clamping), with limits
  swingup_double.png        angles and torques for D1 and A1
  swingup_P2.gif, swingup_D1.gif, swingup_A1.gif   animations of the optimised swing-ups
Requires numpy and matplotlib (Pillow for the GIFs).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

CASES = ["P1", "P1e", "P2s", "P2", "P2c", "D1", "A1"]
LABELS = {
    "P1": "P1 pendulum, no limit, T = 4 s",
    "P1e": "P1e same, Euler model",
    "P2s": "P2s |u| <= 2, T = 4 s",
    "P2": "P2 |u| <= 2, T = 6 s, box QP",
    "P2c": "P2c |u| <= 2, T = 6 s, clamping",
    "D1": "D1 double pendulum, 2 torques",
    "A1": "A1 acrobot, elbow torque",
}


def load(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True)


def animate_pendulum(traj, path: Path, title: str, every: int = 4) -> None:
    t, th = traj["t"], traj["x0"]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)
    (rod,) = ax.plot([], [], "-o", lw=3, color="#1f77b4", markersize=8)
    label = ax.text(-1.25, 1.15, "", fontsize=8)
    idx = list(range(0, len(t), every)) + [len(t) - 1] * 15   # hold the final frame

    def frame(i):
        x, y = np.sin(th[i]), -np.cos(th[i])   # angle from the downward vertical
        rod.set_data([0, x], [0, y])
        label.set_text(f"t = {t[i]:.2f} s   u = {traj['u0'][i]:+.2f}")
        return rod, label

    FuncAnimation(fig, frame, frames=idx, blit=True).save(path, writer=PillowWriter(fps=25))
    plt.close(fig)


def animate_double(traj, path: Path, title: str, every: int = 4) -> None:
    t, a, b = traj["t"], traj["x0"], traj["x1"]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)
    (rod,) = ax.plot([], [], "-o", lw=3, color="#d62728", markersize=7)
    label = ax.text(-2.2, 2.0, "", fontsize=8)
    idx = list(range(0, len(t), every)) + [len(t) - 1] * 15

    def frame(i):
        x1, y1 = np.sin(a[i]), -np.cos(a[i])
        x2, y2 = x1 + np.sin(b[i]), y1 - np.cos(b[i])
        rod.set_data([0, x1, x2], [0, y1, y2])
        label.set_text(f"t = {t[i]:.2f} s")
        return rod, label

    FuncAnimation(fig, frame, frames=idx, blit=True).save(path, writer=PillowWriter(fps=25))
    plt.close(fig)


def main() -> None:
    args = sys.argv[1:]
    gif_dir = None
    if "--gif-dir" in args:
        i = args.index("--gif-dir")
        gif_dir = Path(args[i + 1])
        del args[i:i + 2]
    out = Path(args[0]) if args else Path("out")
    gif_dir = gif_dir or out
    gif_dir.mkdir(parents=True, exist_ok=True)

    # convergence
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in CASES:
        it = load(out / f"swingup_{c}_iters.csv")
        ax.semilogy(it["iter"], it["cost"], label=LABELS[c])
    ax.set_xlabel("iteration"); ax.set_ylabel("cost J"); ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8); ax.set_title("iLQR convergence (examples/swing_up)")
    fig.tight_layout(); fig.savefig(out / "swingup_convergence.png", dpi=130); plt.close(fig)

    # pendulum states and controls
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for c in ["P1", "P2", "P2c"]:
        tr = load(out / f"swingup_{c}_traj.csv")
        a1.plot(tr["t"], tr["x0"], label=LABELS[c])
        a2.plot(tr["t"], tr["u0"], label=LABELS[c])
    a1.axhline(np.pi, color="k", lw=0.8, ls=":"); a1.set_ylabel("theta (rad, 0 = hanging)")
    for lim in (-2, 2):
        a2.axhline(lim, color="k", lw=0.8, ls="--")
    a2.set_ylabel("torque u (N m)"); a2.set_xlabel("t (s)"); a1.legend(fontsize=8)
    for a in (a1, a2):
        a.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "swingup_pendulum.png", dpi=130); plt.close(fig)

    # double pendulum and acrobot
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for col, c in enumerate(["D1", "A1"]):
        tr = load(out / f"swingup_{c}_traj.csv")
        axes[0, col].plot(tr["t"], tr["x0"], label="theta1"); axes[0, col].plot(tr["t"], tr["x1"], label="theta2")
        axes[0, col].axhline(np.pi, color="k", lw=0.8, ls=":"); axes[0, col].set_title(LABELS[c], fontsize=9)
        for name in tr.dtype.names:
            if name.startswith("u"):
                axes[1, col].plot(tr["t"], tr[name], label=name)
        axes[1, col].set_xlabel("t (s)")
        for a in axes[:, col]:
            a.grid(True, alpha=0.3); a.legend(fontsize=8)
    axes[0, 0].set_ylabel("angle (rad)"); axes[1, 0].set_ylabel("torque (N m)")
    fig.tight_layout(); fig.savefig(out / "swingup_double.png", dpi=130); plt.close(fig)

    animate_pendulum(load(out / "swingup_P2_traj.csv"), gif_dir / "swingup_P2.gif", "Pendulum, |u| <= 2 N m (P2)")
    animate_double(load(out / "swingup_D1_traj.csv"), gif_dir / "swingup_D1.gif", "Double pendulum, 2 torques (D1)")
    animate_double(load(out / "swingup_A1_traj.csv"), gif_dir / "swingup_A1.gif", "Acrobot, elbow torque only (A1)")
    print(f"plots written to {out}, GIFs to {gif_dir}")


if __name__ == "__main__":
    main()
