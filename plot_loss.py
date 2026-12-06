"""Plot the training loss curve from loss.csv.

  python plot_loss.py --log runs/ddpm64/loss.csv --out report/loss_curve.pdf
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--out", default="report/loss_curve.pdf")
    p.add_argument("--smooth", type=int, default=200, help="moving-average window in steps")
    a = p.parse_args()

    with open(a.log) as f:
        rows = list(csv.DictReader(f))
    step = np.array([int(r["step"]) for r in rows])
    loss = np.array([float(r["loss"]) for r in rows])
    w = max(1, min(a.smooth, len(loss)))
    ma = np.convolve(loss, np.ones(w) / w, mode="valid")

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(step, loss, color="#9db4d3", lw=0.5, alpha=0.6, label="per step")
    ax.plot(step[w - 1:], ma, color="#1f4e8c", lw=1.6, label=f"moving avg ({w})")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$L_{\mathrm{simple}}$ (MSE)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(f"saved {a.out}; final smoothed loss {ma[-1]:.4f}")


if __name__ == "__main__":
    main()
