"""Write a small fake dataset in the exact DeepSTARR file format, for testing the pipeline without the real data.

Planted signal: GATA (AGATAAG) and AP-1 (TGACTCA) raise dev activity, Dref (TATCGATA) raises hk activity.
Usage: python scripts/make_synthetic_data.py OUT_DIR
"""
import sys
import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "data_synthetic"
rng = np.random.default_rng(1)
DEV, HK = ["AGATAAG", "TGACTCA"], ["TATCGATA"]


def make(n, chrom, split):
    seqs, dev, hk = [], [], []
    for _ in range(n):
        s, d, h = list(rng.choice(list("ACGT"), 249)), 0.0, 0.0
        for m in DEV:
            if rng.random() < 0.15:
                p = rng.integers(0, 240); s[p:p + len(m)] = m; d += 1.5
        for m in HK:
            if rng.random() < 0.15:
                p = rng.integers(0, 240); s[p:p + len(m)] = m; h += 2
        seqs.append("".join(s[:249])); dev.append(d + rng.normal(0, 0.5)); hk.append(h + rng.normal(0, 0.5))
    with open(f"{out}/Sequences_{split}.fa", "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">{chrom}_{1000 * i}_{1000 * i + 248}_+_positive_peaks\n{s}\n")
    pd.DataFrame({"Dev_log2_enrichment": dev, "Hk_log2_enrichment": hk}).to_csv(
        f"{out}/Sequences_activity_{split}.txt", sep="\t", index=False)


import os
os.makedirs(out, exist_ok=True)
make(8000, "chr3L", "Train"); make(1500, "chr2L", "Val"); make(1500, "chr2R", "Test")
print("wrote", out)
