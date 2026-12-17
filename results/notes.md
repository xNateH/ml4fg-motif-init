# Results notes

Running log of findings. Numbers come from the notebook outputs and `results/runs.csv`.

## Compute (Nov 12, 2026)

- No T4 was available in any US zone (all stocked out), so the runs use an **NVIDIA L4** VM instead (`g2-standard-8`, us-central1-c, about $0.85/h). The L4 is a newer, faster card at a similar price.
- The org policy blocks external IPs on VMs. The VM has no public IP. SSH goes through IAP (`--tunnel-through-iap`) and outbound traffic through Cloud NAT.

## 01 · Data and EDA

- Split sizes match the paper: 402,296 train / 40,570 val / 41,186 test, all 249 bp. Only 18 training sequences contain an N (none in val or test).
- Test is chr2R only, as expected. Validation is also chr2R only. Training covers chr2L, 3L, 3R, X, 4 and the heterochromatin contigs.
- Labels (train): dev mean 0.36, sd 1.52, median 0.21. hk mean -0.08, sd 1.64, median -0.27. Dev is roughly bell-shaped with a mild right tail. **Hk has a separate bump around 4 to 6**, a distinct group of strongly active housekeeping enhancers.
- Dev and hk are moderately correlated (Pearson r = 0.43). The scatter has two arms: sequences active for both outputs, and a hk-specific arm with high hk and middling dev.
- Active thresholds (90th percentile of training labels): dev 2.33, hk 1.72. In test, 9.6% (dev) and 10.5% (hk) of sequences pass. Only 3.4% of training sequences are active for both.
- GC content barely relates to activity: r = -0.14 (dev), -0.06 (hk).
- 4-mer PCA (20,000 training sequences): PC1 explains 9.9% and PC2 7.8% of variance. **PC1 is almost exactly GC content** (r = -0.95). PC2 is unrelated to GC (r = -0.02). There are no separate clusters. Active sequences sit in the middle of the cloud and the high-GC end is mostly inactive. A linear fit on the first 10 PCs explains little activity (R² 0.048 dev, 0.014 hk), so k-mer composition alone is a weak predictor and motif arrangement should matter.

## 02 · Baselines (100% training data, seed 0)

- **5-mer ridge:** validation PCC was flat across alpha 1 to 10,000 (dev 0.510-0.511, hk 0.527). Chosen alpha 1000. Test PCC dev 0.516, hk 0.549. On active sequences only, dev 0.182, hk 0.484.
- **Pilot, DeepSTARR 256×7 (622,722 parameters):** about 21 s per epoch on the L4 (full training set, batch 128). Stopped after 20 epochs, best epoch 10, 7.0 min total. Test PCC **dev 0.674, hk 0.752** vs published 0.68 / 0.74, so the reimplementation reproduces the paper (no debugging needed). Active only: dev 0.372, hk 0.662.
- Validation loss bottoms out early (epoch 10) and is noisy afterwards while training loss keeps falling, so the model overfits quickly at lr 0.002.
- At this speed a 100% run takes under 10 minutes, far below the 3 h limit in the plan, so all 3 seeds at 100% are affordable.
- **DeepSTARR 384×19 (668,162 parameters):** about 25 s per epoch, stopped after 16 epochs, best epoch 6, 6.6 min. Test PCC **dev 0.651, hk 0.747**. Active only: dev 0.309, hk 0.656. Compared to 256×7 this is 0.023 lower for dev and 0.005 lower for hk. It also peaks earlier (epoch 6 vs 10), consistent with the wider first layer fitting the training set faster. With one seed I can't tell whether the dev gap is real. It's worth checking with 3 seeds, since the wide layer is the baseline for every motif comparison.
- Both CNNs are far above the ridge baseline (+0.13 to +0.16 dev, +0.20 hk), and the gap is larger on active sequences.

## 03 · Motif initialization at 10% (40,230 training sequences, seed 0, 384×19)

- JASPAR 2024 CORE insects: 286 motifs, length 5 to 21 bp (median 8), 176 longer than 7 bp, 1 longer than 19 bp. Matches the verified facts.
- Planted-consensus check: 285/286 filters peak at the planted position on the VM. Re-running the same check locally gave 286/286, so the one miss is most likely a chance match in that run's random background, not a conversion bug.
- Filter scale: motif filters std 1.660, random filters std 0.0164 (about 100×).
- Runs take about 1 min each (best epoch 6 to 8).

| condition | dev | hk | dev active | hk active |
|---|---|---|---|---|
| random | 0.464 | 0.594 | 0.158 | 0.506 |
| motif_frozen | 0.503 | 0.632 | 0.185 | 0.531 |
| motif_warmup | 0.507 | 0.632 | 0.180 | 0.534 |
| motif_warmup_rescaled | 0.493 | 0.632 | 0.176 | 0.551 |

- Every motif condition beats random, by +0.029 to +0.043 dev and +0.038 hk (all sequences). That closes about a quarter of the gap between random at 10% and random at 100% (0.187 dev, 0.153 hk). **One seed only**, so the pre-registered rule (≥ 0.01 and > 2 seed SDs) can't be checked yet.
- Dev and hk gain about the same so far (warm-up: +0.043 vs +0.038). There's no sign yet of the larger dev benefit I hypothesized.
- **Scaling finding confirmed on real data.** Median correlation between initial and trained motif filters: **0.997 for motif_warmup** vs **0.609 for motif_warmup_rescaled**. Without rescaling the motifs effectively stay frozen, so "warm-up then fine-tune" is the same experiment as "frozen". With rescaling they move a lot (r from 0.374 up to about 0.8), and test PCC is about the same (dev 0.014 lower, hk equal, hk-active 0.017 higher).
- Most-changed motifs in the rescaled run (lowest r): ovo (MA0126.2, 0.374), hr3 (MA2314.1, 0.377), E(spl)m3-HLH (MA2219.1, 0.386), Ets65A (MA2228.1, 0.388), Elba1 (MA1837.2, 0.394), lmd, Hey, croc (0.43). None of them are the GATA, AP-1 or Dref motifs DeepSTARR found most important. The motif analysis (Tomtom) should check whether the important motifs stay put while unused ones drift.

## Final runs (Dec 1, 2026)

90 runs in `results/final_runs.csv` (`scripts/run_grid.py`), all on one NVIDIA L4 (VM `ml4fg-gpu2`, us-central1-a; the old VM's zone had no GPUs). Up to 4 runs shared the GPU, so the `minutes` column is inflated. A full-data run alone takes about 7 min. No run reached the 100-epoch cap (max 23). Mean ± SD over 3 seeds below. Gains are paired by seed (same training subset).

- **Reimplementation:** random 256×7 at 100% gives test PCC dev 0.672, hk 0.752 (paper 0.68 / 0.74).
- **Peer review check (valid):** 384×19 random is worse than 256×7 random at every size: dev 0.461 vs 0.513 (10%), 0.560 vs 0.602 (25%), 0.658 vs 0.672 (100%).
- **Why:** filter width, not count. At 10%: random 384×7 = 256×7 (dev −0.001, hk 0.000), random 256×19 is much worse (dev −0.062, hk −0.049).
- **Motif vs random 384×19:** fine-tuned (rescaled warm-up) passes the pre-registered rule at 10% (dev +0.027±0.008, hk +0.032±0.015) and 25% (+0.026±0.004, +0.021±0.005), not at 100% (+0.006, −0.002). Frozen passes only at 25%.
- **Motif vs random 256×7:** no motif condition beats it at any size. Fine-tuned 384×19 is −0.024 dev at 10%. 256×7 with the 256 most informative motifs (trimmed to 7 bp): fine-tuned −0.020 dev / −0.012 hk at 10%, about 0 at 25% and 100%. Frozen is worse at every size (−0.024 to −0.037).
- **Controls at 10% (vs random 384×19):** shuffled +0.013 / +0.030, permuted +0.016 / +0.033, random PWMs +0.012 / +0.031, single-nucleotide +0.031 / +0.040 (dev / hk). The gain from motif init is mostly not motif-specific, especially for hk.
- **Dev vs hk:** gains are about the same size. There's no sign of the larger dev benefit I hypothesized.
- **Scale and warm-up:** unscaled fine-tuning barely moves the motifs (median r 0.998) but does as well as anything (dev +0.037, hk +0.033). No warm-up: +0.021 / +0.030 with drift 0.510. Rescaled fine-tuned drift: 0.589 (10%), 0.608 (25%), 0.641 (100%).
- **Motif prior:** λ chosen on validation (seed 0) = 0.01 from {0.001, 0.01, 0.1, 1}. Drift 0.728, PCC +0.033 / +0.029 vs random. No better than plain fine-tuning.
- **Motif analysis (100%, seed 0, Tomtom q < 0.05):** filters matching any JASPAR motif: random 20%, frozen 73%, fine-tuned 42%. Motif filters still matching their own motif: frozen 92% (sanity check of the method), fine-tuned 29%.
- **Filter importance (single-filter ablation):** in the fine-tuned model, 17 of the top 20 filters for each output are among the 98 random filters, which carry 58% of the total PCC drop (they are 26% of filters). In the frozen model the top 20 are all motif filters and random filters carry 16–19%. Frozen model, top motif filters: dev GATAd, so, Mitf, Doc2; hk Hsf, schlank, ken, ZIPIC. Trl ranks 11th (dev) and 14th (hk). Dref ranks 371st of 384 for hk. Single-filter ablation underrates redundant motifs (JASPAR has several GATA motifs).

## After the professor's feedback on the final report (Dec 17, 2026)

**Ridge on JASPAR motif scan scores** (`scripts/motif_ridge.py`, `results/motif_ridge.csv`). Every sequence is scanned with the 286 JASPAR insect motifs on both strands (log2 odds against a uniform background). Each motif gives two features, its best hit and its summed odds over all positions. Ridge penalty picked on validation.

- Feature sets on the full training set (test PCC dev / hk): max hit only 0.481 / 0.510, summed odds only 0.504 / 0.538, both 0.520 / 0.564. "Both" was best on validation and is what the report quotes.
- Against the other baselines at 100%: 5-mer ridge 0.516 / 0.549, DeepSTARR 256×7 0.672 / 0.752. So motif content alone is barely better than plain 5-mer counts, and far below the CNN.
- The ridge saturates almost immediately: 10% of the data gives 0.511 / 0.557, 25% gives 0.517 / 0.562, 100% gives 0.520 / 0.564.
- **The interesting bit:** at 10% the motif ridge matches the best CNN for dev (0.511 vs 0.513 for random 256×7), beats every motif-initialized CNN, and is far above random 384×19 (0.461). On active sequences at 10% it beats every CNN (0.251 vs 0.189). The CNN only pulls ahead with more data, so its advantage is in what it learns beyond which motifs are present.

**EDA figure** (`scripts/plot_eda.py` → `figures/fig_final_eda.*`): label distributions with the 90th-percentile active thresholds marked, plus hk against dev (r = 0.43). The final report had no EDA figure before.

**Active-sequence PCC** is now reported in the final report. At 10%, fine-tuned motifs gain 0.025 dev and 0.019 hk over random 384×19, neither clearly passing the pre-registered rule (the per-seed SDs are 0.012 and 0.010). Random 256×7 stays best (0.189 dev, 0.558 hk).
