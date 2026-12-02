# Feedback received so far

## Professor (David Knowles), on the pre-proposal
> Good idea. Yes, I think it would be interesting to include random filters (and possibly filters of all one nucleotide), maybe as an ablation. Probably also helpful to hold the filters fixed for an epoch or two while you train the rest of the model, then unfreeze everything. Think about filter scaling (should probably be log prob space, centered, not sure about scaled).

How it was addressed in the proposal: random-PWM and single-nucleotide ablations, 2-epoch warm-up freeze, centered log-prob filters, rescaling as an ablation.

## Peer review of the proposal (summary)
- Question: how are motifs of different lengths converted, and do they get equal weight? (Answered: centered + zero-padded, BatchNorm evens out scale.)
- Feasibility: run pilots, pre-register thresholds, use a T4 to save credits, subsample for intermediate runs.
- Innovation: prior work exists (DanQ, ExplaiNN). Suggested comparing how motif init helps developmental vs housekeeping activity. (Added as research question 3.)
- Suggestions: mixed motif/random filters with a fixed filter count, same subsets across comparisons, several seeds, ablations on a subsample. (All adopted.)

## Professor, on the proposal (most recent)
> Very good. I might not bother with the 1% data setting since it's so little data. Your "shuffled motif" control shuffles positions within a motif, which preserves column composition and may accidentally retain real information (e.g. GC rich motifs), so it might be good to add a column-permuted-across-motifs control if time allows. Another interesting version of this would be treating the PWMs as priors: still initialize with them, but also add a regularization ("prior") term that punishes SGD drifting too far from the interpretable motifs (main downside being the need to tune the regularization strength).

How it is being addressed: 1% dropped (fractions now 10/25/100%). Column-permuted control implemented (`permute_across` in `src/motifs.py`) as a stretch ablation. Prior penalty implemented (`prior_lambda`, `W0` in `src/train.py`) as a stretch condition, lambda tuned on validation at 10%.
