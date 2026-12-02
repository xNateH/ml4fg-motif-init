import numpy as np
import pandas as pd

BASES = "ACGT"

# byte value of a base -> index 0-3, anything else (N) -> 4
_LUT = np.full(256, 4, dtype=np.uint8)
for i, b in enumerate(BASES):
    _LUT[ord(b)] = i
    _LUT[ord(b.lower())] = i


def read_fasta(path):
    names, seqs, cur = [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
                names.append(line[1:])
            elif line:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return names, seqs


def _to_index(seqs):
    L = len(seqs[0])
    assert all(len(s) == L for s in seqs), "sequences have different lengths"
    return _LUT[np.frombuffer("".join(seqs).encode(), dtype=np.uint8)].reshape(len(seqs), L)


def one_hot(seqs):
    """Equal-length sequences -> uint8 array (n, 4, L). N becomes all zeros."""
    eye = np.vstack([np.eye(4, dtype=np.uint8), np.zeros((1, 4), dtype=np.uint8)])
    return np.ascontiguousarray(eye[_to_index(seqs)].transpose(0, 2, 1))


def load_split(data_dir, split):
    """split is 'Train', 'Val' or 'Test'. Returns names, seqs, X (n,4,249) uint8, y (n,2) float32 [dev, hk]."""
    names, seqs = read_fasta(f"{data_dir}/Sequences_{split}.fa")
    act = pd.read_table(f"{data_dir}/Sequences_activity_{split}.txt")
    assert len(act) == len(seqs), "FASTA and activity file have different lengths"
    y = act[["Dev_log2_enrichment", "Hk_log2_enrichment"]].to_numpy(np.float32)
    return names, seqs, one_hot(seqs), y


def nested_subsets(n, fractions, seed):
    """Indices for each fraction. Smaller fractions are subsets of larger ones."""
    perm = np.random.default_rng(seed).permutation(n)
    return {f: np.sort(perm[: int(round(f * n))]) for f in fractions}


def gc_content(X):
    """One-hot (n,4,L) -> fraction of G or C per sequence."""
    return X[:, 1:3, :].sum(axis=(1, 2)) / X.shape[2]


def kmer_counts(seqs, k, chunk=20000):
    """Dense (n, 4^k) float32 k-mer counts. k-mers containing N are skipped."""
    idx = _to_index(seqs).astype(np.int64)
    n, L = idx.shape
    K = 4 ** k
    out = np.zeros((n, K), dtype=np.float32)
    for start in range(0, n, chunk):
        part = idx[start : start + chunk]
        m = part.shape[0]
        codes = np.zeros((m, L - k + 1), dtype=np.int64)
        valid = np.ones((m, L - k + 1), dtype=bool)
        for j in range(k):
            col = part[:, j : L - k + 1 + j]
            valid &= col < 4
            codes = codes * 4 + np.minimum(col, 3)
        flat = (np.arange(m)[:, None] * K + codes)[valid]
        out[start : start + m] = np.bincount(flat, minlength=m * K).reshape(m, K)
    return out
