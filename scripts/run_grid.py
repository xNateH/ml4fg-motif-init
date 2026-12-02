"""Runs the final experiment grid and appends one row per run to results/final_runs.csv.

Runs that are already in the CSV are skipped, so the script can be restarted after a crash.

Usage (from the repo root):
    python scripts/run_grid.py main baseline baseline_motif arch ablation prior_tune prior
    python scripts/run_grid.py main --max-epochs 3 --data /path/to/synthetic   # quick test
    python scripts/run_grid.py main baseline --fractions 1.0                    # only the full-data runs
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data import load_split, nested_subsets
from src.model import DeepSTARR
from src.motifs import load_jaspar_insects, init_first_layer, information_content
from src.train import train, predict, evaluate, set_seed

FRACTIONS = [0.1, 0.25, 1.0]
SEEDS = [0, 1, 2]
PRIOR_LAMBDAS = [0.001, 0.01, 0.1, 1.0]

# kind: which filters go into the first 286 rows (None = all random)
# freeze: "none", "always" or number of warm-up epochs
CONDITIONS = {
    "random":                {"kind": None,         "freeze": "none",   "rescale": False},
    "motif_frozen":          {"kind": "motif",      "freeze": "always", "rescale": False},
    "motif_finetuned":       {"kind": "motif",      "freeze": 2,        "rescale": True},
    "shuffled":              {"kind": "shuffled",   "freeze": 2,        "rescale": True},
    "motif_warmup_unscaled": {"kind": "motif",      "freeze": 2,        "rescale": False},
    "motif_no_warmup":       {"kind": "motif",      "freeze": "none",   "rescale": True},
    "random_pwm":            {"kind": "random_pwm", "freeze": 2,        "rescale": True},
    "single_nt":             {"kind": "single_nt",  "freeze": 2,        "rescale": True},
    "permuted":              {"kind": "permuted",   "freeze": 2,        "rescale": True},
    "motif_prior":           {"kind": "motif",      "freeze": 2,        "rescale": True},
}

FIELDS = ["model", "condition", "fraction", "seed", "prior_lambda", "best_epoch", "epochs_run", "minutes",
          "val_loss", "pcc_dev", "pcc_hk", "pcc_dev_active", "pcc_hk_active", "drift_median_r"]


def grid(name, out_csv):
    """List of (model, condition, fraction, seed, prior_lambda) for one named grid."""
    if name == "main":
        return [("deepstarr_384x19", c, f, s, 0.0)
                for f in FRACTIONS for s in SEEDS for c in ["random", "motif_frozen", "motif_finetuned", "shuffled"]]
    if name == "baseline":
        return [("deepstarr_256x7", "random", f, s, 0.0) for f in FRACTIONS for s in SEEDS]
    if name == "baseline_motif":
        return [("deepstarr_256x7", c, f, s, 0.0)
                for f in FRACTIONS for s in SEEDS for c in ["motif_frozen", "motif_finetuned"]]
    if name == "arch":
        # separates the effect of filter count from filter width (random init, 10%)
        return [(m, "random", 0.1, s, 0.0) for s in SEEDS for m in ["deepstarr_384x7", "deepstarr_256x19"]]
    if name == "ablation":
        return [("deepstarr_384x19", c, 0.1, s, 0.0) for s in SEEDS
                for c in ["motif_warmup_unscaled", "motif_no_warmup", "random_pwm", "single_nt", "permuted"]]
    if name == "prior_tune":
        return [("deepstarr_384x19", "motif_prior", 0.1, 0, lam) for lam in PRIOR_LAMBDAS]
    if name == "prior":
        lam = best_prior_lambda(out_csv)
        return [("deepstarr_384x19", "motif_prior", 0.1, s, lam) for s in SEEDS]
    raise ValueError(f"unknown grid {name}")


def best_prior_lambda(out_csv):
    """Lambda with the lowest validation loss among the tuning runs (seed 0, 10%)."""
    rows = [r for r in read_rows(out_csv) if r["condition"] == "motif_prior" and r["seed"] == "0"]
    assert len(rows) == len(PRIOR_LAMBDAS), "run the prior_tune grid first"
    return float(min(rows, key=lambda r: float(r["val_loss"]))["prior_lambda"])


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def run_key(model, condition, fraction, seed, lam):
    return (model, condition, f"{float(fraction):g}", str(int(seed)), f"{float(lam):g}")


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def motif_drift(W0, W1, mask):
    """Median correlation between each motif filter before and after training."""
    W0, W1 = W0[mask].flatten(1).cpu().numpy(), W1[mask].flatten(1).cpu().numpy()
    return float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(W0, W1)]))


def select_motifs(pfms, n, width):
    """The n motifs with the most information in their best `width`-bp window (all of them if they fit)."""
    if len(pfms) <= n:
        return pfms
    def best_window_ic(pfm):
        ic = information_content(pfm)
        return np.convolve(ic, np.ones(width), mode="valid").max() if len(ic) >= width else ic.sum()
    keep = sorted(np.argsort([-best_window_ic(p) for p in pfms])[:n])
    return [pfms[i] for i in keep]


def run_one(model_name, condition, fraction, seed, lam, data, pfms, active_thr, device, args):
    cfg = CONDITIONS[condition]
    n_filters, width = map(int, model_name.split("_")[1].split("x"))  # e.g. deepstarr_384x19
    idx = nested_subsets(len(data["Train"][1]), FRACTIONS, seed=seed)[fraction]
    X_tr = torch.from_numpy(data["Train"][2][idx])
    y_tr = torch.from_numpy(data["Train"][3][idx])

    set_seed(seed)
    model = DeepSTARR(n_filters, width)
    mask, W0 = None, None
    if cfg["kind"] is not None:
        mask, W0 = init_first_layer(model, select_motifs(pfms, n_filters, width), cfg["kind"],
                                    seed=seed, rescale=cfg["rescale"])

    out = train(model, X_tr, y_tr, data["X_va"], data["y_va"], device, max_epochs=args.max_epochs,
                motif_mask=mask, freeze=cfg["freeze"], prior_lambda=lam, W0=W0, verbose=False)
    res = evaluate(data["Test"][3], predict(model, data["X_te"], device), active_thr)

    drift = motif_drift(W0, model.first_layer.weight.detach(), mask) if mask is not None else float("nan")
    torch.save(model.state_dict(),
               os.path.join(args.models, f"{model_name}_{condition}_f{fraction:g}_s{seed}_l{lam:g}.pt"))
    return {"model": model_name, "condition": condition, "fraction": fraction, "seed": seed, "prior_lambda": lam,
            "best_epoch": out["best_epoch"], "epochs_run": out["epochs_run"], "minutes": round(out["minutes"], 2),
            "val_loss": round(out["best_val_loss"], 5), **{k: round(v, 5) for k, v in res.items()},
            "drift_median_r": round(drift, 5) if drift == drift else ""}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("grids", nargs="+")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results/final_runs.csv")
    p.add_argument("--models", default="results/models")
    p.add_argument("--thresholds", default="results/active_thresholds.json")
    p.add_argument("--max-epochs", type=int, default=100)
    p.add_argument("--fractions", type=float, nargs="+", default=FRACTIONS,
                   help="only run these training fractions")
    p.add_argument("--reverse", action="store_true", help="run each grid from the end (to split work between two jobs)")
    args = p.parse_args()
    os.makedirs(args.models, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("device:", device, flush=True)

    data = {s: load_split(args.data, s) for s in ["Train", "Val", "Test"]}
    data["X_va"] = torch.from_numpy(data["Val"][2])
    data["y_va"] = torch.from_numpy(data["Val"][3])
    data["X_te"] = torch.from_numpy(data["Test"][2])
    thr = json.load(open(args.thresholds))
    active_thr = [thr["dev"], thr["hk"]]
    pfms = [m["pfm"] for m in load_jaspar_insects()]

    for name in args.grids:
        done = {run_key(r["model"], r["condition"], r["fraction"], r["seed"], r["prior_lambda"])
                for r in read_rows(args.out)}
        todo = [g for g in grid(name, args.out) if run_key(*g) not in done and g[2] in args.fractions]
        if args.reverse:
            todo = todo[::-1]
        print(f"=== grid {name}: {len(todo)} runs to do", flush=True)
        for i, g in enumerate(todo):
            t0 = time.time()
            row = run_one(*g, data, pfms, active_thr, device, args)
            append_row(args.out, row)
            print(f"[{name} {i + 1}/{len(todo)}] {g[0]} {g[1]:22s} f={g[2]:<4g} s={g[3]} l={g[4]:<5g} "
                  f"epochs {row['epochs_run']:3d}  PCC dev {row['pcc_dev']:.3f} hk {row['pcc_hk']:.3f}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("=== ALL DONE", flush=True)


if __name__ == "__main__":
    main()
