"""Ridge regression on JASPAR motif scan scores.

A non-deep baseline that uses only motif content: every sequence is scanned with the 286
JASPAR insect motifs and summarised by a few hundred numbers, then a ridge regression
predicts dev and hk activity. Comparing it with the 5-mer ridge and with DeepSTARR says how
much of the signal is in motif presence alone and how much the CNN adds on top.

Features per motif (both strands, log2 odds against a uniform background):
  max  - the best hit anywhere in the sequence
  occ  - log2 of the summed odds over all positions ("occupancy")
The feature set is picked on the validation set.

Usage:
  python scripts/motif_ridge.py --data data --out results/motif_ridge.csv
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_split, nested_subsets
from src.motifs import load_jaspar_insects
from src.train import evaluate

FRACTIONS = [0.1, 0.25, 1.0]
SEEDS = [0, 1, 2]
ALPHAS = [0.1, 1, 10, 100, 1000, 10000, 100000]


def log_odds(pfm, pseudocount=0.01):
    """Probabilities (L,4) -> log2 odds against a uniform background, same pseudocount as the filters."""
    p = (pfm + pseudocount) / (1 + 4 * pseudocount)
    return np.log2(p / 0.25)


def scan(X, motifs, device, batch=2048):
    """One-hot (n,4,L) -> (max scores, occupancy scores), each (n, n_motifs), over both strands.

    Motifs are grouped by length so every motif is scanned with its own exact width.
    """
    n = len(X)
    order, by_len = [], {}
    for i, m in enumerate(motifs):
        by_len.setdefault(len(m["pfm"]), []).append(i)
    kernels = []
    for L, idx in sorted(by_len.items()):
        w = np.stack([log_odds(motifs[i]["pfm"]) for i in idx])  # (k, L, 4)
        fwd = torch.tensor(w.transpose(0, 2, 1), dtype=torch.float32)  # (k, 4, L)
        rev = torch.flip(fwd, dims=[1, 2])  # reverse complement
        kernels.append((torch.cat([fwd, rev]).to(device), len(idx)))
        order.extend(idx)
    inv = np.argsort(order)  # back to the original motif order

    mx = np.empty((n, len(motifs)), dtype=np.float32)
    occ = np.empty((n, len(motifs)), dtype=np.float32)
    for s in range(0, n, batch):
        xb = torch.tensor(np.asarray(X[s : s + batch]), dtype=torch.float32, device=device)
        mx_parts, occ_parts = [], []
        for k, nk in kernels:
            sc = torch.nn.functional.conv1d(xb, k)  # (b, 2*nk, positions)
            both = torch.stack([sc[:, :nk], sc[:, nk:]])  # strands
            mx_parts.append(both.amax(dim=(0, 3)))
            occ_parts.append(torch.logsumexp(both * np.log(2), dim=(0, 3)) / np.log(2))
        mx[s : s + batch] = torch.cat(mx_parts, 1).cpu().numpy()[:, inv]
        occ[s : s + batch] = torch.cat(occ_parts, 1).cpu().numpy()[:, inv]
    return mx, occ


def fit_ridge(Xtr, ytr, Xva, yva, Xte, yte, thr):
    """Standardise, pick the ridge penalty on validation, return (alpha, val scores, test scores).

    Solved from the (features x features) normal equations, which is cheap here and avoids
    making float64 copies of the whole feature matrix.
    """
    mu, sd = Xtr.mean(0, dtype=np.float64), Xtr.std(0, dtype=np.float64) + 1e-8
    ym = ytr.mean(0, dtype=np.float64)

    def z(X):
        return (X.astype(np.float64) - mu) / sd

    ztr = z(Xtr)
    gram = ztr.T @ ztr
    rhs = ztr.T @ (ytr.astype(np.float64) - ym)
    del ztr
    vals, vecs = np.linalg.eigh(gram)
    proj = vecs.T @ rhs
    zva, zte = z(Xva), z(Xte)

    best = None
    for alpha in ALPHAS:
        w = vecs @ (proj / (vals + alpha)[:, None])
        val = evaluate(yva, zva @ w + ym, thr)
        score = val["pcc_dev"] + val["pcc_hk"]
        if best is None or score > best[0]:
            best = (score, alpha, val, evaluate(yte, zte @ w + ym, thr))
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/motif_ridge.csv")
    ap.add_argument("--thresholds", default="results/active_thresholds.json")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    thr_json = json.load(open(args.thresholds))
    thr = [thr_json["dev"], thr_json["hk"]]

    motifs = load_jaspar_insects()
    print(f"{len(motifs)} JASPAR insect motifs, device {device}", flush=True)

    feats, y = {}, {}
    for split in ["Train", "Val", "Test"]:
        t0 = time.time()
        _, _, X, y[split] = load_split(args.data, split)
        mx, occ = scan(X, motifs, device)
        feats[split] = {"max": mx, "occ": occ}
        print(f"{split}: {len(X)} sequences scanned in {time.time() - t0:.0f}s", flush=True)
        del X

    def get(split, name, idx=None):
        f = feats[split]
        X = np.hstack([f["max"], f["occ"]]) if name == "both" else f[name]
        return X if idx is None else X[idx]

    rows = []
    # feature set chosen on validation, using the full training set
    choice = None
    for name in ["max", "occ", "both"]:
        alpha, val, test = fit_ridge(get("Train", name), y["Train"], get("Val", name), y["Val"],
                                     get("Test", name), y["Test"], thr)
        print(f"features {name:>4}: alpha {alpha:>7}  val dev {val['pcc_dev']:.3f} hk {val['pcc_hk']:.3f}"
              f"  test dev {test['pcc_dev']:.3f} hk {test['pcc_hk']:.3f}", flush=True)
        rows.append({"features": name, "fraction": 1.0, "seed": 0, "alpha": alpha, **test})
        score = val["pcc_dev"] + val["pcc_hk"]
        if choice is None or score > choice[0]:
            choice = (score, name)
    name = choice[1]
    print(f"\nchosen feature set: {name}", flush=True)

    # the chosen feature set on the same training subsets the CNNs used
    n = len(y["Train"])
    for seed in SEEDS:
        subsets = nested_subsets(n, FRACTIONS, seed=seed)
        for frac in FRACTIONS:
            if frac == 1.0 and seed > 0:
                continue  # the full set does not depend on the seed
            idx = subsets[frac]
            alpha, val, test = fit_ridge(get("Train", name, idx), y["Train"][idx],
                                         get("Val", name), y["Val"],
                                         get("Test", name), y["Test"], thr)
            print(f"{name} {frac:>5} seed {seed}: alpha {alpha:>7} "
                  f" test dev {test['pcc_dev']:.3f} hk {test['pcc_hk']:.3f}", flush=True)
            rows.append({"features": name, "fraction": frac, "seed": seed, "alpha": alpha, **test})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    import csv
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
