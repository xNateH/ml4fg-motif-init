"""Motif analysis of trained models: filter PFMs, Tomtom matches to JASPAR, and single-filter ablation.

Writes one CSV per model to results/analysis/, one row per first-layer filter.

Usage (from the repo root, after run_grid.py):
    python scripts/analyze_models.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.analysis import filter_pfms, trim, match_to_jaspar, filter_importance
from src.data import load_split
from src.model import DeepSTARR
from src.motifs import load_jaspar_insects

# full-data, seed 0 models
MODELS = {
    "random": "deepstarr_384x19_random_f1_s0_l0.pt",
    "motif_frozen": "deepstarr_384x19_motif_frozen_f1_s0_l0.pt",
    "motif_finetuned": "deepstarr_384x19_motif_finetuned_f1_s0_l0.pt",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--models", default="results/models")
    p.add_argument("--out", default="results/analysis")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, X_te, y_te = load_split(args.data, "Test")
    X_te = torch.from_numpy(X_te)
    motifs = load_jaspar_insects()
    jaspar = [m["pfm"] for m in motifs]
    n_motifs = len(motifs)

    for name, fname in MODELS.items():
        model = DeepSTARR(384, 19)
        model.load_state_dict(torch.load(os.path.join(args.models, fname), map_location="cpu"))

        pfms, n_sites = filter_pfms(model, X_te, device)
        q = match_to_jaspar([trim(pf) for pf in pfms], jaspar)
        best = q.argmin(axis=1)
        base, drops = filter_importance(model, X_te, y_te, device)

        rows = []
        for f in range(len(pfms)):
            is_motif = name != "random" and f < n_motifs
            rows.append({
                "filter": f,
                "is_motif": is_motif,
                "init_id": motifs[f]["id"] if is_motif else "",
                "init_name": motifs[f]["name"] if is_motif else "",
                "n_sites": int(n_sites[f]),
                "best_id": motifs[best[f]]["id"],
                "best_name": motifs[best[f]]["name"],
                "best_q": q[f, best[f]],
                "own_q": q[f, f] if is_motif else np.nan,
                "drop_dev": drops[f, 0],
                "drop_hk": drops[f, 1],
            })
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, f"filters_{name}.csv"), index=False)
        np.save(os.path.join(args.out, f"pfms_{name}.npy"), pfms)
        print(f"{name}: base PCC dev {base[0]:.3f} hk {base[1]:.3f} | "
              f"filters matching JASPAR (q<0.05): {(df.best_q < 0.05).mean():.2f} | "
              f"motif filters still matching own motif: "
              f"{(df.own_q[df.is_motif] < 0.05).mean() if df.is_motif.any() else float('nan'):.2f}", flush=True)
    print("=== ANALYSIS DONE", flush=True)


if __name__ == "__main__":
    main()
