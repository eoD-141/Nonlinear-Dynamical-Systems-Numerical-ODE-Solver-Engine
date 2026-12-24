#!/usr/bin/env python3
"""Plot the CSV output of examples/mpc_adaptive (v0.7).

Usage:  python python/plot_v070.py [out_dir] [--img-dir DIR]     (default: ./out)
Writes to --img-dir (default: out_dir):
  adaptive_mass.png     +10 % mass: angle, mass estimate with its 2-sigma band, for controllers B, C and D
  adaptive_bias.png     bias of 0.2 N m: angle error near upright and the bias estimate
  adaptive_summary.png  time to upright against the true mass, all controllers, range over the noise seeds
  adaptive_payload.png  mass jump while balancing: invisible until the kick
Requires numpy and matplotlib.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"A": "#7f7f7f", "B": "#d62728", "C": "#1f77b4", "D": "#2ca02c"}
NAMES = {"A": "A: v0.6, raw sensors", "B": "B: filter, nominal parameters", "C": "C: adaptive (v0.7)", "D": "D: knows the truth"}


def load(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True)


def band(ax, t, traj, i: int, name: str) -> None:
    est, sd = traj[f"ph{i}"], traj[f"psd{i}"]
    ax.fill_between(t, est - 2 * sd, est + 2 * sd, color=COLORS["C"], alpha=0.2, lw=0, label="±2 standard deviations")
    ax.plot(t, est, color=COLORS["C"], label="estimate")
    ax.plot(t, traj[f"p{i}"], "k--", lw=1, label="true value")
    ax.set_ylabel(name)
    ax.legend(fontsize=8, loc="lower right")


def finish(fig, path: Path) -> None:
    for ax in fig.axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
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

    # ---- mass error ----
    runs = {c: load(out / f"adaptive_R1_m110_{c}_traj.csv") for c in "BCD"}
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    for c, r in runs.items():
        ax[0].plot(r["t"], r["x0"], color=COLORS[c], ls="--" if c == "D" else "-", label=NAMES[c])
    ax[0].axhline(np.pi, color="k", lw=0.8, ls=":")
    ax[0].set_ylabel("angle (rad, dotted = upright)")
    ax[0].set_title("Pendulum 10 % heavier than the nominal model (noise seed 1)", fontsize=10)
    ax[0].legend(fontsize=8, loc="lower right")
    band(ax[1], runs["C"]["t"], runs["C"], 0, "mass (kg)")
    ax[1].set_ylim(0.9, 1.3)
    ax[1].set_xlabel("t (s)")
    finish(fig, img / "adaptive_mass.png")

    # ---- torque bias ----
    runs = {c: load(out / f"adaptive_R2_d02_{c}_traj.csv") for c in "ABCD"}
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    for c, r in runs.items():
        ax[0].plot(r["t"], np.degrees(np.remainder(r["x0"], 2 * np.pi) - np.pi), color=COLORS[c], ls="--" if c == "D" else "-",
                   label=NAMES[c])
    ax[0].set_ylim(-4, 6)
    ax[0].set_ylabel("angle from upright (degrees)")
    ax[0].set_title("Unknown torque bias of 0.2 N m (noise seed 1)", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper left")
    band(ax[1], runs["C"]["t"], runs["C"], 1, "torque bias (N m)")
    ax[1].set_ylim(-0.1, 0.5)
    ax[1].set_xlabel("t (s)")
    finish(fig, img / "adaptive_bias.png")

    # ---- summary ----
    with open(out / "adaptive_summary.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["case"].startswith("R1_m")]
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, c in enumerate("ABCD"):
        rc = [r for r in rows if r["ctl"] == c]
        x = np.arange(len(rc)) + 0.18 * (k - 1.5)
        med, lo, hi = (np.array([float(r[q]) for r in rc]) for q in ("t_med", "t_min", "t_max"))
        ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="o", color=COLORS[c], capsize=3, label=NAMES[c])
        for xi, r in zip(x, rc):
            if int(r["upright"]) < int(r["seeds"]):
                ax.annotate(f"{r['upright']}/{r['seeds']}", (xi, float(r["t_max"])), xytext=(0, 5), textcoords="offset points",
                            fontsize=7, ha="center")
    ax.margins(y=0.1)
    ax.set_xticks(range(6), [r["case"][4:] for r in rows if r["ctl"] == "A"])
    ax.set_xlabel("true mass (kg); the nominal model has 1.00")
    ax.set_ylabel("time to upright (s)")
    ax.set_title("Median and range over the noise seeds, runs that end upright (n/20 where some do not)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    finish(fig, img / "adaptive_summary.png")

    # ---- payload ----
    r = load(out / "adaptive_R7_C_traj.csv")
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    ax[0].plot(r["t"], r["x0"], color=COLORS["C"])
    ax[0].set_ylabel("angle (rad)")
    ax[0].set_title("Mass jumps to 1.1 kg at t = 10 s while balancing; kick of 1.5 rad/s at t = 15 s", fontsize=10)
    band(ax[1], r["t"], r, 0, "mass (kg)")
    ax[1].set_ylim(0.9, 1.25)
    ax[1].set_xlabel("t (s)")
    finish(fig, img / "adaptive_payload.png")


if __name__ == "__main__":
    main()
