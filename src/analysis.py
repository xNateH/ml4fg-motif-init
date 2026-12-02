import numpy as np
import torch
import torch.nn.functional as F
from memelite import tomtom


@torch.no_grad()
def filter_pfms(model, X, device, threshold=0.5, batch_size=500):
    """Turn each first-layer filter into a PFM from the subsequences that activate it (Koo & Eddy 2019).

    A position counts as a hit when the filter's activation (after batch norm and ReLU) is above
    `threshold` times that filter's maximum over X. The PFM is the base frequency of the
    filter-width window around every hit. Returns PFMs (n_filters, 4, width) and hit counts.
    """
    model.eval().to(device)
    block = model.conv1[:3]  # conv, batch norm, ReLU (before max pooling)
    width = model.first_layer.kernel_size[0]
    pad = (width - 1) // 2  # matches padding="same" for odd widths

    fmax = None
    for i in range(0, len(X), batch_size):
        a = block(X[i : i + batch_size].to(device).float())
        m = a.amax(dim=(0, 2))
        fmax = m if fmax is None else torch.maximum(fmax, m)

    counts, n_sites = 0, 0
    for i in range(0, len(X), batch_size):
        x = X[i : i + batch_size].to(device).float()
        hits = (block(x) > threshold * fmax[None, :, None]) & (fmax[None, :, None] > 0)
        windows = F.pad(x, (pad, width - 1 - pad)).unfold(2, width, 1)  # (n, 4, L, width)
        n, c, L, w = windows.shape
        # sum of the windows at every hit, as one matrix product: (F, n*L) @ (n*L, 4*width)
        hits_flat = hits.float().permute(1, 0, 2).reshape(hits.shape[1], n * L)
        windows_flat = windows.permute(0, 2, 1, 3).reshape(n * L, c * w)
        counts = counts + (hits_flat @ windows_flat).reshape(-1, c, w)
        n_sites = n_sites + hits.sum(dim=(0, 2))

    counts, n_sites = counts.cpu().numpy(), n_sites.cpu().numpy()
    pfms = (counts + 0.25) / (counts.sum(axis=1, keepdims=True) + 1)  # small pseudocount
    return pfms, n_sites


def information_content(pfm):
    """Bits per position for a (4, L) PFM."""
    return 2 + (pfm * np.log2(pfm)).sum(axis=0)


def trim(pfm, min_ic=0.2, min_len=4):
    """Drop low-information positions at both ends of a (4, L) PFM."""
    ic = information_content(pfm)
    keep = np.where(ic >= min_ic)[0]
    if len(keep) == 0:
        return pfm
    start, end = keep[0], keep[-1] + 1
    if end - start < min_len:
        mid = (start + end) // 2
        start, end = max(0, mid - min_len // 2), min(pfm.shape[1], mid - min_len // 2 + min_len)
    return pfm[:, start:end]


def bh_qvalues(p):
    """Benjamini-Hochberg q-values along the last axis."""
    p = np.nan_to_num(np.asarray(p, dtype=float), nan=1.0)
    order = np.argsort(p, axis=-1)
    ranked = np.take_along_axis(p, order, axis=-1)
    m = p.shape[-1]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[..., ::-1], axis=-1)[..., ::-1]
    out = np.empty_like(q)
    np.put_along_axis(out, order, np.minimum(q, 1), axis=-1)
    return out


def match_to_jaspar(query_pfms, jaspar_pfms):
    """Tomtom every query (4, L) PFM against the JASPAR PFMs (L, 4).

    Returns the q-value matrix (n_query, n_jaspar), with q-values computed per query across targets.
    """
    targets = [np.ascontiguousarray(p.T, dtype=np.float64) for p in jaspar_pfms]
    p = tomtom([np.ascontiguousarray(q, dtype=np.float64) for q in query_pfms], targets)[0]
    return bh_qvalues(p)


@torch.no_grad()
def filter_importance(model, X, y, device, batch_size=4096):
    """Drop in test PCC per output when each first-layer filter's output is set to zero.

    Returns the full model's PCC [dev, hk] and an array (n_filters, 2) of PCC drops when each filter is removed.
    """
    model.eval().to(device)
    state = {"off": None}

    def hook(module, inputs, output):
        if state["off"] is not None:
            output[:, state["off"]] = 0
        return output

    handle = model.conv1.register_forward_hook(hook)
    Xd = X.to(device)

    def pcc():
        p = torch.cat([model(Xd[i : i + batch_size].float()).cpu() for i in range(0, len(Xd), batch_size)]).numpy()
        return np.array([np.corrcoef(y[:, j], p[:, j])[0, 1] for j in range(2)])

    base = pcc()
    drops = np.zeros((model.first_layer.out_channels, 2))
    for f in range(model.first_layer.out_channels):
        state["off"] = f
        drops[f] = base - pcc()
    state["off"] = None
    handle.remove()
    return base, drops
