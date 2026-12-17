# Motif-initialized CNNs for enhancer activity

COMS4762 (Machine Learning for Functional Genomics) project, Nathan Haile.

Does starting DeepSTARR's first-layer filters from known JASPAR motifs help it predict enhancer activity from less data, and how do those motifs change during training?

**Short answer:** motif initialization raised test PCC by about 0.03 for a DeepSTARR version with wide 384×19 first-layer filters at 10% of the data, but the original 256×7 model with random filters did better than every motif model. Control filters with no real motif content gave most of the same gain. A ridge regression on JASPAR motif scan scores matches the best CNN at 10% of the data, so motif content carries much of the signal where data is scarce. Details are in `final_report/final_report.pdf`.

## Setup

```bash
pip install -r requirements.txt
bash data/download.sh        # ~200 MB from the Stark lab server
```

The data is the DeepSTARR UMI-STARR-seq release (de Almeida et al. 2022, https://data.starklab.org/almeida/DeepSTARR/Data), used as released. A gzipped copy is in [this Google Drive folder](https://drive.google.com/drive/folders/116oxRs20-V1Qy1J0qDRZzQhbIocyalgS). One-hot encoding and the 10%/25% subsets are made in code (`src/data.py`), so there is no separate processed-data file. All run results are in `results/` (`final_runs.csv` has one row per final run).

## Final experiments

```bash
python scripts/run_grid.py main baseline baseline_motif arch ablation prior_tune prior   # ~3 GPU-hours on an L4
python scripts/analyze_models.py
```
Then run `notebooks/04_final_results.ipynb` for the figures.

## Notebooks (run in order)

| Notebook | What it does |
|---|---|
| `01_data_eda` | Loads the data, label distributions, GC content, k-mer PCA. Saves active-enhancer thresholds. |
| `02_baselines` | k-mer ridge regression, DeepSTARR with the original (256×7) and wide (384×19) first layer on full data. |
| `03_motif_init` | JASPAR motifs → filters, sanity checks, first motif-initialization runs on 10% of the data. |
| `04_final_results` | Final figures and tables from `results/final_runs.csv` and `results/analysis/`. |

Every run appends a row to `results/runs.csv`. Figures go to `figures/` as PDF and PNG.

## Code

- `src/data.py`: loading, one-hot encoding, subsets, k-mer counts
- `src/model.py`: DeepSTARR in PyTorch
- `src/motifs.py`: JASPAR loading, motif-to-filter conversion, controls
- `src/train.py`: training loop (early stopping, motif freezing, prior penalty) and evaluation
- `src/analysis.py`: filter → motif (top-activating subsequences), Tomtom matching, single-filter ablation
- `scripts/run_grid.py`: final experiment grid (all conditions × 10/25/100% × 3 seeds), resumable
- `scripts/analyze_models.py`: motif analysis of the full-data models
- `scripts/plot_results.py`: interim bar chart of test PCC for every run in `results/runs.csv`
- `scripts/motif_ridge.py`: ridge regression on JASPAR motif scan scores, the motif-only baseline (`results/motif_ridge.csv`)
- `scripts/plot_eda.py`: label distribution figure for the final report (`figures/fig_final_eda.*`)

## Reports

- `final_report/final_report.pdf`: final report. Build with `latexmk -pdf final_report.tex` inside `final_report/` (needs biber).
- `report/interim.pdf`: interim report.

Figure 1 is drawn in TikZ (`fig_overview.tex`). The other figures come from the notebooks.
