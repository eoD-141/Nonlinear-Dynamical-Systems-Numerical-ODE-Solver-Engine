#!/usr/bin/env python3
"""Plot the CSV output of examples/mpc_swing_up (v0.6).

Usage:  python python/plot_v060.py [out_dir] [--img-dir DIR]     (default: ./out)
Writes to --img-dir (default: out_dir):
  mpc_receding.png   theta(t) and u(t): nominal, +10 % mass, and a 1.5 rad/s kick at t = 15 s
  mpc_sweeps.png     time to upright against horizon length, and solve time against horizon length
  mpc_m110.gif       swing-up of the 10 % heavier pendulum (the controller plans with the nominal mass)
  mpc_kick.gif       recovery from the 1.5 rad/s kick
Requires numpy and matplotlib (Pillow for the GIFs).
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


def load(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True)


def animate(traj, path: Path, title: str, t0: float, t1: float, every: int = 6) -> None:
    t, th = traj["t"], traj["x0"]
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=9)
    (rod,) = ax.plot([], [], "-o", lw=3, color="#1f77b4", markersize=8)
    label = ax.text(-1.25, 1.12, "", fontsize=8)
    inside = np.flatnonzero((t >= t0) & (t <= t1))
    idx = list(inside[::every]) + [inside[-1]] * 12   # hold the final frame

    def frame(i):
        rod.set_data([0, np.sin(th[i])], [0, -np.cos(th[i])])   # angle from the downward vertical
        label.set_text(f"t = {t[i]:5.2f} s   u = {traj['u0'][i]:+.2f} N m")
        return rod, label

    FuncAnimation(fig, frame, frames=idx, blit=True).save(path, writer=PillowWriter(fps=round(100 / every)))
    plt.close(fig)


def main() -> None:
    args = sys.argv[1:]
    img = None
    if "--img-dir" in args:
        i = args.index("--img-dir")
        img = Path(args[i + 1])
        del args[i:i + 2]
    out = Path(args[0]) if args else Path("out")
    img = img or out
    img.mkdir(parents=True, exist_ok=True)

    nominal = load(out / "mpc_R2_none_traj.csv")
    heavy = load(out / "mpc_R2_m110_traj.csv")
    kick = load(out / "mpc_R3_kick15_none_traj.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharex="col", sharey="row")
    for traj, label, color in ((nominal, "nominal plant", "#1f77b4"), (heavy, "plant 10 % heavier", "#d62728")):
        m = traj["t"] <= 14
        axes[0, 0].plot(traj["t"][m], traj["x0"][m], color=color, label=label)
        axes[1, 0].step(traj["t"][m], traj["u0"][m], where="post", color=color, lw=1)
    m = (kick["t"] >= 14) & (kick["t"] <= 22)
    axes[0, 1].plot(kick["t"][m], kick["x0"][m], color="#1f77b4", label="nominal plant")
    axes[1, 1].step(kick["t"][m], kick["u0"][m], where="post", color="#1f77b4", lw=1)
    axes[0, 0].set_title("Swing-up from rest", fontsize=10)
    axes[0, 1].set_title("Kick of 1.5 rad/s at t = 15 s", fontsize=10)
    for ax in axes[0]:
        ax.axhline(np.pi, color="k", lw=0.8, ls=":"); ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("t (s)")
        for lim in (-2, 2):
            ax.axhline(lim, color="k", lw=0.8, ls="--")
    axes[0, 0].set_ylabel("theta (rad, dotted = upright)"); axes[1, 0].set_ylabel("torque u (N m), dashed = limit")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Receding-horizon MPC, 5 s horizon, 1 iLQR iteration per 10 ms step", fontsize=11)
    fig.tight_layout(); fig.savefig(img / "mpc_receding.png", dpi=130); plt.close(fig)

    sweep = img / "mpc_sweeps.png"
    with open(out / "mpc_summary.csv", newline="") as f:
        rows = {r["run"]: r for r in csv.DictReader(f)}
    horizons = [50, 100, 200, 300, 400, 500, 600]
    if f"R4_K{horizons[0]}_none" in rows:   # absent after --quick
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
        for tag, label, color in (("none", "nominal plant", "#1f77b4"), ("m110", "plant 10 % heavier", "#d62728")):
            up = [float(rows[f"R4_K{k}_{tag}"]["t_upright"]) for k in horizons]
            good = [(k / 100, u) for k, u in zip(horizons, up) if u >= 0]
            a1.plot(*zip(*good), "o-", color=color, label=label)
        failed = [k / 100 for k in horizons if float(rows[f"R4_K{k}_none"]["t_upright"]) < 0
                  and float(rows[f"R4_K{k}_m110"]["t_upright"]) < 0]
        a1.plot(failed, [0] * len(failed), "kx", label="neither plant got upright in 20 s")
        a1.set_xlabel("horizon (s)"); a1.set_ylabel("upright from t = (s)"); a1.set_ylim(-0.7, 14); a1.legend(fontsize=8)
        for key, label in (("ms_median", "median"), ("ms_p99", "99th percentile"), ("ms_max", "maximum")):
            a2.semilogy([k / 100 for k in horizons], [float(rows[f"R4_K{k}_none"][key]) for k in horizons], "o-", label=label)
        a2.axhline(10, color="k", lw=0.8, ls="--"); a2.text(0.5, 7.2, "control step, 10 ms", fontsize=8)
        a2.set_xlabel("horizon (s)"); a2.set_ylabel("solve time per step (ms)"); a2.legend(fontsize=8)
        for ax in (a1, a2):
            ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout(); fig.savefig(sweep, dpi=130); plt.close(fig)

    animate(heavy, img / "mpc_m110.gif", "MPC, pendulum 10 % heavier than its model", 0, 12)
    animate(kick, img / "mpc_kick.gif", "MPC, kicked by 1.5 rad/s at t = 15 s", 14.5, 20)
    print(f"plots written to {img}")


if __name__ == "__main__":
    main()
