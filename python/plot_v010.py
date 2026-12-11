#!/usr/bin/env python3
"""Plot the CSV output of examples/lorenz_and_vanderpol.

Usage:  python python/plot_v010.py [out_dir]     (default: ./out)
Writes PNG figures next to the CSV files. Requires numpy and matplotlib.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> np.ndarray:
    """Load a trajectory CSV (first line may be a '# ...' comment)."""
    with open(path) as f:
        skip = 1 if f.readline().startswith("#") else 0
    return np.genfromtxt(path, delimiter=",", skip_header=skip, names=True)


def lorenz(out: Path) -> None:
    fig = plt.figure(figsize=(12, 5))
    for i, (name, title) in enumerate([("lorenz_rk4.csv", "RK4, h = 0.01"),
                                       ("lorenz_dp45.csv", "DP45, rtol = 1e-8")]):
        d = load(out / name)
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.plot(d["x0"], d["x1"], d["x2"], lw=0.4)
        ax.set(title=f"Lorenz attractor ({title})", xlabel="x", ylabel="y", zlabel="z")
    fig.tight_layout()
    fig.savefig(out / "lorenz_attractor.png", dpi=150)
    plt.close(fig)


def vanderpol(out: Path) -> None:
    runs = [("vdp_cn.csv", "Crank-Nicolson"), ("vdp_be.csv", "Backward Euler"), ("vdp_dp45.csv", "DP45 (every 100th step)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, label in runs:
        d = load(out / name)
        axes[0].plot(d["t"], d["x0"], lw=0.8, label=label)
        if "dp45" not in name:   # strided file misses the fast jumps and its h column is not the step size
            axes[1].plot(d["x0"], d["x1"], lw=0.6, label=label)
            axes[2].semilogy(d["t"][1:], d["h"][1:], lw=0.6, label=label)
    axes[0].set(title="Van der Pol, mu = 500", xlabel="t", ylabel="x")
    axes[1].set(title="Phase portrait (limit cycle)", xlabel="x", ylabel="x'", yscale="symlog")
    axes[2].set(title="Accepted step size", xlabel="t", ylabel="h")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "vanderpol.png", dpi=150)
    plt.close(fig)


def summary(out: Path) -> None:
    with open(out / "summary.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        print(f"{r['system']:10s} {r['solver']:16s} accepted={r['accepted']:>8s} f_evals={r['f_evals']:>9s} wall_ms={float(r['wall_ms']):8.1f}")


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")
    lorenz(out)
    vanderpol(out)
    summary(out)
    print(f"figures written to {out.resolve()}")


if __name__ == "__main__":
    main()
