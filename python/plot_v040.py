#!/usr/bin/env python3
"""Plot the CSV output of examples/duffing_chaos (v0.4).

Usage:  python python/plot_v040.py [out_dir]     (default: ./out)
Writes next to the CSV files:
  duffing_bifurcation.png  stroboscopic bifurcation diagram with lambda_1(gamma) below it
  duffing_sections.png     stroboscopic Poincare sections at gamma = 0.338 and 0.35
  duffing_accuracy.png     section-point error, Henon step vs linear interpolation
Requires numpy and matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", names=True)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")

    # bifurcation diagram + largest Lyapunov exponent on a shared gamma axis
    b = load(out / "duffing_bifurcation.csv")
    ly = load(out / "duffing_lyapunov.csv")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(b["gamma"], b["x"], ".", ms=0.8, color="#1f3b73", alpha=0.7)
    ax1.set(ylabel="x(mT)", title="Forced Duffing, delta 0.1, alpha -1, beta 1, omega 1.4: stroboscopic samples")
    ax1.grid(True, alpha=0.3)
    ax2.plot(ly["gamma"], ly["lambda1"], lw=0.8, color="#b5452b")
    ax2.axhline(0.0, color="k", lw=0.6)
    ax2.set(xlabel="gamma", ylabel="lambda_1")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "duffing_bifurcation.png", dpi=150)

    # sections
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, g in zip(axes, ["0.338", "0.350"]):
        p = out / f"duffing_section_{g}.csv"
        if not p.exists():
            continue
        d = load(p)
        ax.plot(d["x"], d["v"], ".", ms=1.5 if len(d) > 100 else 6, color="#1f3b73")
        ax.set(title=f"gamma = {g}  ({len(d)} points)", xlabel="x", ylabel="v")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Stroboscopic Poincare sections, t = m 2 pi / omega")
    fig.tight_layout()
    fig.savefig(out / "duffing_sections.png", dpi=150)

    # accuracy
    a = load(out / "duffing_accuracy.csv")
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.loglog(a["rtol"], a["henon_max_err_v"], "o-", label="Henon step (DP5)")
    ax.loglog(a["rtol"], a["linear_max_err_v"], "s--", label="linear interpolation")
    ax.set(xlabel="DP45 rtol", ylabel="max |v error| at section points",
           title="x = 1 crossings, gamma = 0.30, vs rtol 1e-13")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "duffing_accuracy.png", dpi=150)
    print(f"wrote duffing_bifurcation.png, duffing_sections.png, duffing_accuracy.png in {out}")


if __name__ == "__main__":
    main()
