"""EDA figure for the final report: training label distributions and the dev/hk relationship.

Usage: python scripts/plot_eda.py --data data --out figures
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_split

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--thresholds", default="results/active_thresholds.json")
    args = ap.parse_args()

    _, _, _, y = load_split(args.data, "Train")
    thr = json.load(open(args.thresholds))

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.5))
    for ax, j, key, color, title in [(axes[0], 0, "dev", "#2F6DB5", "Developmental"),
                                     (axes[1], 1, "hk", "#D9622B", "Housekeeping")]:
        ax.hist(y[:, j], bins=100, color=color)
        ax.axvline(thr[key], color="black", ls="--", lw=1)
        ax.text(thr[key], ax.get_ylim()[1] * 0.93, " active", fontsize=8, va="top")
        ax.set_xlabel(f"{key} log2 enrichment")
        ax.set_ylabel("sequences")
        ax.set_title(title, fontsize=9)

    r = np.corrcoef(y[:, 0], y[:, 1])[0, 1]
    axes[2].hexbin(y[:, 0], y[:, 1], gridsize=55, bins="log", cmap="viridis")
    axes[2].set_xlabel("dev log2 enrichment")
    axes[2].set_ylabel("hk log2 enrichment")
    axes[2].set_title(f"Pearson r = {r:.2f}", fontsize=9)

    plt.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    plt.savefig(f"{args.out}/fig_final_eda.pdf", bbox_inches="tight")
    plt.savefig(f"{args.out}/fig_final_eda.png", dpi=200, bbox_inches="tight")
    print(f"dev/hk Pearson r = {r:.3f}")
    print(f"active thresholds: dev {thr['dev']:.2f}, hk {thr['hk']:.2f}")
    print(f"share above threshold: dev {(y[:, 0] > thr['dev']).mean():.3f}, "
          f"hk {(y[:, 1] > thr['hk']).mean():.3f}")


if __name__ == "__main__":
    main()
