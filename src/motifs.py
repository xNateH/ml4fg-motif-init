import numpy as np
import torch
from pyjaspar import jaspardb

BASES = "ACGT"


def load_jaspar_insects(release="JASPAR2024"):
    """JASPAR CORE insect motifs as a list of dicts with id, name and pfm (L x 4 probabilities, ACGT order)."""
    motifs = jaspardb(release=release).fetch_motifs(collection="CORE", tax_group=["insects"])
    out = []
    for m in motifs:
        counts = np.array([m.counts[b] for b in BASES], dtype=np.float64).T
        out.append({"id": m.matrix_id, "name": m.name, "pfm": counts / counts.sum(axis=1, keepdims=True)})
    return out


def information_content(pfm, eps=1e-9):
    return (2 + (pfm * np.log2(pfm + eps)).sum(axis=1))


def pfm_to_filter(pfm, width=19, pseudocount=0.01):
    """Probabilities -> centered log2 probabilities, placed in the middle of a width-bp window (width x 4).

    Each position is centered by subtracting its mean over the 4 bases. Padded positions are zero.
    Motifs longer than `width` keep the `width` consecutive positions with the most information.
    """
    p = (pfm + pseudocount) / (1 + 4 * pseudocount)
    w = np.log2(p)
    w = w - w.mean(axis=1, keepdims=True)
    L = len(w)
    if L > width:
        ic = information_content(pfm)
        start = int(np.argmax(np.convolve(ic, np.ones(width), mode="valid")))
        w, L = w[start : start + width], width
    out = np.zeros((width, 4))
    left = (width - L) // 2
    out[left : left + L] = w
    return out


# ---- controls: each returns a list of PFMs with the same lengths as the real motifs ----

def shuffle_within(pfms, rng):
    """Shuffle positions inside each motif. Keeps each motif's column composition."""
    return [pfm[rng.permutation(len(pfm))] for pfm in pfms]


def permute_across(pfms, rng):
    """Pool every column from every motif, shuffle, and deal them back out with the original lengths."""
    cols = np.concatenate(pfms)[rng.permutation(sum(len(p) for p in pfms))]
    out, i = [], 0
    for pfm in pfms:
        out.append(cols[i : i + len(pfm)])
        i += len(pfm)
    return out


def random_pwms(pfms, rng):
    """Columns drawn from a flat Dirichlet distribution."""
    return [rng.dirichlet(np.ones(4), size=len(pfm)) for pfm in pfms]


def single_nucleotide(pfms, rng, p_main=0.97):
    """All-A, all-C, all-G or all-T filters, cycling through the four bases."""
    out = []
    for i, pfm in enumerate(pfms):
        col = np.full(4, (1 - p_main) / 3)
        col[i % 4] = p_main
        out.append(np.tile(col, (len(pfm), 1)))
    return out


CONTROLS = {
    "motif": lambda pfms, rng: pfms,
    "shuffled": shuffle_within,
    "permuted": permute_across,
    "random_pwm": random_pwms,
    "single_nt": single_nucleotide,
}


def init_first_layer(model, pfms, kind="motif", seed=0, rescale=False):
    """Overwrite the first len(pfms) filters of model.first_layer with motif-based filters.

    Remaining filters keep their random initialization. Returns a boolean mask over filters
    (True = motif filter) and a copy of the initial motif weights, for freezing or the prior penalty.
    """
    rng = np.random.default_rng(seed)
    conv = model.first_layer
    n_out, _, width = conv.weight.shape
    assert len(pfms) <= n_out, "more motifs than filters"
    filters = np.stack([pfm_to_filter(p, width) for p in CONTROLS[kind](pfms, rng)])  # (m, width, 4)
    w = torch.tensor(filters.transpose(0, 2, 1), dtype=conv.weight.dtype)  # (m, 4, width)
    with torch.no_grad():
        if rescale:
            # match the standard deviation of the random filters (the whole random layer if motifs fill it)
            random_rows = conv.weight[len(pfms):] if len(pfms) < n_out else conv.weight
            w = w * (random_rows.std() / w.std())
        conv.weight[: len(pfms)] = w
        conv.bias[: len(pfms)] = 0
    mask = torch.zeros(n_out, dtype=torch.bool)
    mask[: len(pfms)] = True
    return mask, conv.weight.detach().clone()


def consensus(pfm):
    return "".join(BASES[i] for i in pfm.argmax(axis=1))
