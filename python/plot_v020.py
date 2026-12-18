#!/usr/bin/env python3
"""Plot the CSV output of examples/energy_drift (v0.2).

Usage:  python python/plot_v020.py [out_dir]     (default: ./out)
Writes energy_drift.png next to the CSV files: one panel per system, relative energy
error |H - H0| / E_ref against t on a log scale. Requires numpy and matplotlib.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SYSTEMS = [
    ("kepler", "Kepler, e = 0.6 (1000 orbits)",
     ["verlet", "forest_ruth4", "implicit_midpoint", "gauss_legendre4", "rk4", "dp45_1e-6", "dp45_1e-10"]),
    ("pendulum", "Simple pendulum, amplitude 2 rad",
     ["verlet", "forest_ruth4", "rk4", "dp45_1e-6", "dp45_1e-10"]),
    ("double_pendulum", "Double pendulum, theta0 = (pi/2, pi/2)",
     ["implicit_midpoint", "implicit_mid_loose", "gauss_legendre4", "rk4", "dp45_1e-6", "dp45_1e-10",
      "crank_nicolson"]),
]
SYMPLECTIC = {"verlet", "forest_ruth4", "implicit_midpoint", "implicit_mid_loose", "gauss_legendre4"}


def load(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", skip_header=1, names=True)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (system, title, solvers) in zip(axes, SYSTEMS):
        for solver in solvers:
            path = out / f"energy_{system}_{solver}.csv"
            if not path.exists():
                continue
            d = load(path)
            t, e = d["t"], np.maximum(d["dE_rel"], 1e-17)   # avoid log(0) at t = 0
            ax.plot(t, e, lw=0.8, ls="-" if solver in SYMPLECTIC else "--", label=solver)
        ax.set(title=title, xlabel="t", ylabel="relative energy error", yscale="log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Solid: symplectic (fixed step). Dashed: non-symplectic.")
    fig.tight_layout()
    fig.savefig(out / "energy_drift.png", dpi=150)
    print(f"wrote {out / 'energy_drift.png'}")


if __name__ == "__main__":
    main()
