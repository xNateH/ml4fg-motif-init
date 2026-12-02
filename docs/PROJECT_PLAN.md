# ML4FG Project Plan: Motif-initialized CNNs for enhancer activity

Nathan Haile · COMS4762 (Fall 2026) · individual project
Last updated: Nov 11, 2026

This is the working reference for the whole project. Section 1–4 are the full scope. Section 5 is the interim report plan. Section 6 tracks open questions and decisions.

---

## 1. The project in one paragraph

DeepSTARR is a CNN that predicts enhancer activity (developmental and housekeeping) from 249 bp DNA sequences. Its first-layer filters tend to learn transcription factor (TF) motifs that are already catalogued in JASPAR. I test whether **starting** those filters from known JASPAR motifs, instead of random weights, helps the model learn from less data, how the motifs change during training, and whether developmental and housekeeping enhancers benefit differently.

**Research questions**
1. Does motif initialization improve test performance, especially with less training data?
2. How do motif filters change when fine-tuned (stay put, shift, become a different motif)?
3. Do developmental and housekeeping enhancers benefit differently? (Hypothesis: developmental benefits more, since it relies on more diverse motifs like GATA, AP-1, twist, Trl, while housekeeping relies mostly on Dref.)

---

## 2. Data

| Item | Details |
|---|---|
| Enhancer data | DeepSTARR UMI-STARR-seq, *Drosophila* S2 cells. FASTA + tab-separated activity files from `data.starklab.org/almeida/DeepSTARR/Data/` (also on Zenodo, doi 10.5281/zenodo.5502060) |
| Splits | 402,296 train / 40,570 val / 41,186 test, 249 bp each. Test = chromosome 2R |
| Labels | `Dev_log2_enrichment`, `Hk_log2_enrichment` (continuous, skewed toward low activity) |
| Motifs | JASPAR 2024 CORE insects via `pyjaspar`: 286 PFMs, all *D. melanogaster*, 5–21 bp (median 8), 176 longer than 7 bp |
| Storage | One-hot as `uint8` (~400 MB for train), cast to float per batch |

Note: the original DeepSTARR training notebook does **not** use reverse-complement augmentation. I match that.

---

## 3. Model and experiments (final scope)

### Model
PyTorch reimplementation of DeepSTARR: 4 conv layers (each Conv → BatchNorm → ReLU → MaxPool(2)), 2 dense layers (256, 256, dropout 0.4), two linear heads. Loss = MSE(dev) + MSE(hk).

Original hyperparameters (from the authors' notebook): Adam, lr 0.002, batch 128, max 100 epochs, early stopping patience 10 on val loss with best weights restored. Conv layers 2–4: 60×3, 60×5, 120×3, `same` padding.

**Change for this project:** first layer is **384 filters × 19 bp** (original is 256 × 7) so all 286 motifs fit. ~0.67M params vs 0.62M original. Checked once against the original architecture.

### Motif → filter conversion
1. PFM + pseudocount → probabilities → log probabilities.
2. Center each position: subtract the mean over the 4 bases (professor's suggestion: "log prob space, centered").
3. Place in the middle of the 19 bp window, zero-pad the rest.
4. The other 98 filters stay randomly initialized in every condition. Filter count is always 384.

### Data fractions
**10%, 25%, 100%** of the training set, nested and fixed per seed. (1% dropped per professor feedback — too little data.) *To confirm, see Q2.*

### Main conditions (all fractions × 3 seeds = 36 runs)
| # | Name | What it is |
|---|---|---|
| 1 | Random | Baseline, standard init for all 384 filters |
| 2 | Motif frozen | 286 motif filters fixed for all of training |
| 3 | Motif warm-up → fine-tune | Motif filters frozen for 2 epochs, then everything trains |
| 4 | Shuffled motif | Like 3, but positions within each motif are shuffled |

### Ablations (10% data × 3 seeds, compared to condition 3)
| Name | Purpose | Priority |
|---|---|---|
| No warm-up | Does the freeze period matter? | Core |
| Rescaled filters | Match random-init variance. Does scale matter? | Core |
| Random PWMs | Dirichlet-sampled columns, real motif lengths | Core |
| Single-nucleotide filters | All-A/C/G/T, real motif lengths | Core |
| **Column-permuted across motifs** | Columns pooled from all motifs and redrawn into fake motifs. Fixes a weakness in the shuffled control, which keeps each motif's own column composition (e.g. GC-rich motifs stay GC-rich). *Professor's suggestion.* | Stretch |
| **Motif prior (regularized)** | Init from motifs + penalty λ‖W − W₀‖² on motif filters, so they can't drift far. Tune λ on val at 10% with 1 seed (e.g. 4 log-spaced values), then 3 seeds at best λ. *Professor's suggestion.* | Stretch |

### Evaluation
- Test set (chr 2R), each output separately.
- Pearson correlation (PCC), main metric. Published: 0.68 dev, 0.74 hk.
- PCC on active enhancers only (so predicting the many low values right doesn't inflate scores).
- Pre-registered threshold: motif init "helps" at a fraction if mean PCC beats random by ≥ 0.01 **and** by > 2 seed SDs.
- Main figure: test PCC vs. training fraction, one line per condition, one panel per output.
- Motif analysis: convert trained filters back to motifs (top-activating subsequences, Koo & Eddy) → match to JASPAR with Tomtom. Filter ablation (zero one filter, measure PCC drop) per output.

### Compute
GCP credits (class education credits), T4 GPU. Class doc tips: raise the GPU quota from 0 to 1 when prompted (auto-approved), and us-east4-b has been the most reliable region for T4s. VS Code can connect over SSH after `gcloud compute ssh-config`. Pilot run first to measure time. If a full-data run takes > 3 h, drop to 2 seeds at 100%.

---

## 4. Milestones

| Milestone | What | Status |
|---|---|---|
| Pre-proposal | | Done |
| Proposal | | Done, feedback received |
| **Interim report** | Data + EDA + baselines + first motif runs | **Next** (due date: Q1) |
| Final report | All main conditions + ablations + motif analysis. 3–5 pages | |
| Video | 3 minutes (1 + 2N), ~3 slides | |

---

## 5. Interim report plan

**Requirements** (N = 1): 1–3 pages. Title, Introduction (with citations), Data (with EDA and PCA), Methods, Preliminary results, Next steps, References (≥ 3). Optional: questions for the professor.

### 5a. Work to do

**Must have**
1. **Load data** and check counts, sequence lengths, split sizes, missing values.
2. **EDA**
   - Histograms of dev and hk labels.
   - Dev vs. hk scatter + correlation.
   - Fraction of sequences above an "active" threshold (to define the active-enhancer subset used in evaluation).
   - **PCA of k-mer counts** (4-mers, 256 features) on a subsample, colored by dev and hk activity. The guidelines explicitly ask for PCA.
   - GC content vs. activity.
3. **Motif setup**: download the 286 JASPAR insect motifs, plot the length distribution, implement the conversion, and sanity-check that a motif filter responds most strongly to its own consensus sequence.
4. **Baselines**
   - **k-mer ridge regression** (cheap, non-deep). Gives a floor to compare the CNN against.
   - **DeepSTARR reimplementation, random init, 100% data** (the pilot). Check PCC vs. published and record time per epoch.
   - **Original 256×7 vs. widened 384×19**, both random init, 100% data, 1 seed each.

**Should have**
5. **First motif runs at 10%**: conditions 1, 2, 3 with 1 seed each. Clearly labeled as preliminary.

**Not for interim**: other fractions, multiple seeds, ablations, motif analysis.

### 5b. Report outline (~2–3 pages)

| Section | Content | Figure |
|---|---|---|
| Title + name | Same title as proposal | |
| Introduction | Bio question, data, approach, related work (DeepSTARR, JASPAR, DanQ, ExplaiNN). Adapted from proposal, present tense | **Fig 1**: cartoon of the idea (sequence → CNN with motif-initialized first layer → dev/hk activity) |
| Data | Dataset description, counts, preprocessing, EDA findings | **Fig 2**: label histograms + dev vs. hk scatter. **Fig 3**: k-mer PCA colored by activity |
| Methods | Model, conversion, conditions, training details, baselines | |
| Preliminary results | Baseline PCCs vs. published, architecture check, first motif runs, any data issues | **Fig 4**: bar chart of test PCC by model, per output |
| Next steps | Remaining runs, ablations incl. the two new ones from feedback, motif analysis, risks | |
| References | DeepSTARR, JASPAR, DanQ, ExplaiNN, Koo & Eddy, Tomtom | |
| Questions (optional) | e.g. how to choose λ range for the motif prior | |

### 5c. Code layout (private GitHub repo, public before final report)

```
ml4fg-motif-init/
  data/            download script only (data itself not committed)
  src/
    data.py        load FASTA + labels, one-hot, nested subsets
    model.py       DeepSTARR in PyTorch, configurable first layer
    motifs.py      JASPAR download, PFM → filter, controls
    train.py       training loop, early stopping, warm-up freezing, prior penalty
    evaluate.py    PCC overall + active-only, per output
  notebooks/
    01_eda.ipynb
    02_baselines.ipynb
    03_motif_runs.ipynb
  results/         CSV of every run (config, seed, fraction, PCCs, time)
```

Every run writes one row to a results CSV so the final figures can be built from one table.

---

## 6. Open questions and decision log

### Open questions
- **Q1.** When is the interim report due?
- **Q2.** Data fractions: OK with 10% / 25% / 100%? (Using this as the default until confirmed.)

### Decisions
| Date | Decision | Why |
|---|---|---|
| Oct 2026 | Individual project | Full-time job, irregular hours |
| Oct 2026 | First layer 384 × 19 | 286 motifs > 256 filters; 176 motifs longer than 7 bp |
| Oct 2026 | Warm-up freeze 2 epochs, centered log-prob filters, scaling as ablation | Professor feedback on proposal |
| Oct 2026 | Dev vs. hk comparison as RQ3 | Peer feedback |
| Nov 2026 | Drop 1% fraction | Professor: too little data |
| Nov 2026 | Add column-permuted-across-motifs control (stretch) | Professor: within-motif shuffle keeps composition |
| Nov 2026 | Add motif-prior regularization condition (stretch) | Professor suggestion |
| Nov 2026 | No reverse-complement augmentation | Matches original DeepSTARR notebook |
| Nov 2026 | Compute on GCP credits (T4) | Already claimed |
| Nov 2026 | Private GitHub repo, made public before the final report | Final report requires public code |
| Nov 2026 | BatchNorm momentum = PyTorch default (0.1), not Keras' 0.99 | Keras setting made running stats lag badly at small data fractions |
| Nov 2026 | Reset Adam state for the first layer when motif filters unfreeze | Otherwise first post-warm-up steps are ~3x too large |
| Nov 2026 | Added `motif_warmup_rescaled` to the interim runs | Motif filters start ~100x larger than random ones, so unscaled fine-tuned filters barely move (test run: median r 1.00 vs 0.88 rescaled). May become a main condition |
| Nov 12, 2026 | `motif_warmup_rescaled` replaces `motif_warmup` as the main fine-tuned condition (called `motif_finetuned` in the final runs). Unscaled warm-up stays as an ablation. Confirmed by Nathan going ahead with the final runs | Real-data 10% run: unscaled fine-tuned motifs barely moved (median r 0.997, same as frozen), rescaled ones did (median r 0.609) at similar PCC. Without rescaling, 'fine-tuned' and 'frozen' are the same experiment |
| Nov 12, 2026 | GPU is an L4 (g2-standard-8, us-central1-c), not a T4 | No T4 capacity in any US zone. Similar price (~$0.85/h), faster. The org policy blocks external IPs, so the VM uses IAP SSH + Cloud NAT |
| Dec 1, 2026 | Added random 256×7 at 10/25/100% × 3 seeds | Peer review of the interim: the 384×19 random model was worse than 256×7 on dev, so motif gains might be over a handicapped baseline. The review was right |
| Dec 1, 2026 | Added 256×7 motif models (256 most informative motifs trimmed to 7 bp, frozen and fine-tuned) | Tests whether motifs help the strong original architecture |
| Dec 1, 2026 | Added random 384×7 and 256×19 at 10% | Separates filter count from filter width. Width is what hurts |
| Dec 1, 2026 | Motif prior λ grid {0.001, 0.01, 0.1, 1} instead of {0.01, …, 10} | Synthetic test showed λ = 1 already nearly freezes the motifs |
| Dec 1, 2026 | Final runs on an L4 VM `ml4fg-gpu2` in us-central1-a | The first VM's zone was out of GPUs. Same machine type, so runs are comparable |
