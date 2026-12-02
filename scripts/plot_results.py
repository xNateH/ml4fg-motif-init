"""Bar chart of test PCC for every run in results/runs.csv (report version of fig_results).

Usage: python scripts/plot_results.py   (run from the repo root)
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RUNS = "results/runs.csv"
OUT = "figures/fig_results_report"
PUBLISHED = {"pcc_dev": 0.68, "pcc_hk": 0.74}

NAMES = {
    ("kmer_ridge", "-"): "5-mer ridge",
    ("deepstarr_256x7", "random"): "CNN 256×7, random",
    ("deepstarr_384x19", "random"): "CNN 384×19, random",
    ("deepstarr_384x19", "motif_frozen"): "motif, frozen",
    ("deepstarr_384x19", "motif_warmup"): "motif, warm-up",
    ("deepstarr_384x19", "motif_warmup_rescaled"): "motif, warm-up, rescaled",
}
GREY, BLUE, ORANGE = "#74736e", "#2a78d6", "#eb6834"

runs = pd.read_csv(RUNS)
runs = runs.groupby(["model", "init", "fraction"], as_index=False)[["pcc_dev", "pcc_hk"]].mean()
runs["name"] = [NAMES[(m, i)] for m, i in zip(runs.model, runs.init)]
runs["order"] = [list(NAMES).index((m, i)) for m, i in zip(runs.model, runs.init)]
runs = runs.sort_values(["fraction", "order"], ascending=[False, True]).reset_index(drop=True)
runs["label"] = runs.name + " (" + (runs.fraction * 100).round().astype(int).astype(str) + "%)"
colors = [GREY if f == 1 else (BLUE if i == "random" else ORANGE) for f, i in zip(runs.fraction, runs.init)]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, col, title in zip(axes, ["pcc_dev", "pcc_hk"], ["Developmental", "Housekeeping"]):
    ax.barh(runs.label, runs[col], color=colors, height=0.72)
    for y, v in enumerate(runs[col]):
        ax.text(v - 0.012, y, f"{v:.3f}", va="center", ha="right", fontsize=8.5, color="white")
    ax.axvline(PUBLISHED[col], c="black", ls="--", lw=1)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("test PCC")
    ax.set_title(title, fontsize=10.5)
    ax.tick_params(axis="y", length=0)
axes[0].invert_yaxis()
fig.legend(handles=[Patch(color=GREY, label="100% of training data"),
                    Patch(color=BLUE, label="10%, random init"),
                    Patch(color=ORANGE, label="10%, motif init"),
                    Line2D([], [], c="black", ls="--", lw=1, label="DeepSTARR paper")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.08))
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(f"{OUT}.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}.png", dpi=200, bbox_inches="tight")
