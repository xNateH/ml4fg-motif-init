import copy
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, X, device, batch_size=2048):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True).float()
        out.append(model(xb).cpu())
    return torch.cat(out).numpy()


def train(model, X_tr, y_tr, X_va, y_va, device, *, lr=2e-3, batch_size=128, max_epochs=100,
          patience=10, motif_mask=None, freeze="none", prior_lambda=0.0, W0=None, verbose=True):
    """Train with early stopping on validation loss (best weights restored).

    X_* are uint8 tensors (n,4,L), y_* float tensors (n,2).
    freeze: 'none', 'always', or an int = number of epochs the motif filters stay frozen.
    prior_lambda > 0 adds lambda * ||W - W0||^2 over the motif filters.
    """
    model.to(device)
    X_tr, y_tr = X_tr.to(device), y_tr.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    conv = model.first_layer

    if motif_mask is not None:
        mask = motif_mask.to(device)
        state = {"frozen": freeze != "none"}
        conv.weight.register_hook(lambda g: g.masked_fill(mask[:, None, None], 0) if state["frozen"] else g)
        conv.bias.register_hook(lambda g: g.masked_fill(mask, 0) if state["frozen"] else g)
        if W0 is not None:
            W0 = W0.to(device)

    best_loss, best_state, best_epoch, wait = np.inf, None, 0, 0
    history = []
    t0 = time.time()
    for epoch in range(max_epochs):
        if motif_mask is not None and isinstance(freeze, int):
            if state["frozen"] and epoch >= freeze:
                # fresh Adam state for the first layer so its first unfrozen steps are normal-sized
                opt.state.pop(conv.weight, None)
                opt.state.pop(conv.bias, None)
            state["frozen"] = epoch < freeze

        model.train()
        perm = torch.randperm(len(X_tr), device=device)
        total = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            pred = model(X_tr[idx].float())
            loss = F.mse_loss(pred[:, 0], y_tr[idx, 0]) + F.mse_loss(pred[:, 1], y_tr[idx, 1])
            if prior_lambda > 0:
                loss = loss + prior_lambda * ((conv.weight[mask] - W0[mask]) ** 2).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        p_va = torch.from_numpy(predict(model, X_va, device))
        val_loss = (F.mse_loss(p_va[:, 0], y_va[:, 0]) + F.mse_loss(p_va[:, 1], y_va[:, 1])).item()
        history.append({"epoch": epoch + 1, "train_loss": total / len(X_tr), "val_loss": val_loss})
        if verbose:
            print(f"epoch {epoch + 1:3d}  train {total / len(X_tr):.4f}  val {val_loss:.4f}  "
                  f"({time.time() - t0:.0f}s)")

        if val_loss < best_loss:
            best_loss, best_epoch, wait = val_loss, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return {"history": history, "best_epoch": best_epoch, "best_val_loss": best_loss,
            "minutes": (time.time() - t0) / 60, "epochs_run": len(history)}


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(y, p, active_thr):
    """PCC per output on all sequences and on active ones (label above the given threshold)."""
    res = {}
    for j, name in enumerate(["dev", "hk"]):
        res[f"pcc_{name}"] = pearson(y[:, j], p[:, j])
        act = y[:, j] > active_thr[j]
        res[f"pcc_{name}_active"] = pearson(y[act, j], p[act, j])
    return res


def log_result(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
