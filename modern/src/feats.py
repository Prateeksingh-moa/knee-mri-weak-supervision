"""Shared helpers for experiments on the extracted window features.

- load_features: window features on GPU + per-window study/plane/seq ids
- study_targets: one row per study with fold, holdout, gold and LLM labels
- probe / evaluate: multi-label logistic-regression probe with fold-wise out-of-fold predictions,
  scored against the verified (gold) labels and against the LLM labels
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .common import LLM_DIR, SPLITS, gold_mask, label_cols, read_train

FEAT_DIR = Path(os.environ.get("KNEE_FEATS", "/ssd_scratch/prateek.singh/knee_features"))
N_FOLDS = 5


def study_targets():
    """DataFrame indexed by StudyInstanceUID: fold, holdout, gold, <label>_gold, <label>_llm (soft)."""
    tr = read_train()
    labels = label_cols(tr)
    df = tr[["StudyInstanceUID"]].copy()
    df["gold"] = gold_mask(tr).values
    for c in labels:
        df[f"{c}_gold"] = tr[c]
    soft = pd.read_csv(LLM_DIR / "soft_labels.csv").set_index("StudyInstanceUID")
    for c in labels:
        df[f"{c}_llm"] = df.StudyInstanceUID.map(soft[c]).fillna(0.0)
    df = df.merge(pd.read_csv(SPLITS)[["StudyInstanceUID", "fold", "holdout"]], on="StudyInstanceUID")
    return df.set_index("StudyInstanceUID"), labels


def train_targets(t, labels):
    """Binary training target: verified label where available, else LLM soft label >= 0.5."""
    y = np.stack([np.where(t[f"{c}_gold"].notna(), t[f"{c}_gold"], t[f"{c}_llm"] >= 0.5) for c in labels], 1)
    return y.astype(np.float32)


def load_features(model, device="cuda"):
    """Return feats (N, D) fp16 tensor on device and the window index DataFrame."""
    index = pd.read_parquet(FEAT_DIR / "index.parquet")
    feats = np.load(FEAT_DIR / model / "feats.npy", mmap_mode="r")
    out = torch.empty(feats.shape, dtype=torch.float16, device=device)
    step = 100_000
    for i in range(0, len(feats), step):
        out[i:i + step] = torch.from_numpy(np.ascontiguousarray(feats[i:i + step])).to(device)
    return out, index


def group_mean(feats, group_ids, n_groups):
    """Mean of feature rows per integer group id -> (n_groups, D) float32."""
    d = feats.shape[1]
    acc = torch.zeros(n_groups, d, device=feats.device)
    cnt = torch.zeros(n_groups, device=feats.device)
    gid = torch.as_tensor(group_ids, device=feats.device)
    step = 100_000
    for i in range(0, len(feats), step):
        acc.index_add_(0, gid[i:i + step], feats[i:i + step].float())
        cnt.index_add_(0, gid[i:i + step], torch.ones(len(gid[i:i + step]), device=feats.device))
    return acc / cnt.clamp(min=1).unsqueeze(1)


def fit_logreg(x, y, wd, epochs=300, lr=0.05):
    """Full-batch multi-label logistic regression on GPU. x (n, d) standardised, y (n, L)."""
    w = torch.zeros(x.shape[1], y.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(y.shape[1], device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=lr, max_iter=epochs, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + wd * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def probe(study_x, t, labels, wds=(1e-4, 1e-3, 1e-2, 1e-1), fold_x=None):
    """Out-of-fold probe over the non-holdout studies.

    study_x: (n_studies, d) tensor aligned with t.index, or None if fold_x is given.
    fold_x : optional dict fold -> (n_studies, d) tensor (embeddings from a model trained without that fold).
    Returns dict wd -> OOF probability DataFrame (non-holdout studies x labels).
    """
    y_all = torch.tensor(train_targets(t, labels), device="cuda")
    dev = ~t.holdout.values
    out = {}
    for wd in wds:
        pred = np.full((len(t), len(labels)), np.nan, np.float32)
        for k in range(N_FOLDS):
            x = (fold_x[k] if fold_x is not None else study_x).float()
            tr_m = dev & (t.fold.values != k)
            te_m = dev & (t.fold.values == k)
            mu, sd = x[tr_m].mean(0), x[tr_m].std(0) + 1e-6
            xs = (x - mu) / sd
            w, b = fit_logreg(xs[tr_m], y_all[tr_m], wd)
            pred[te_m] = torch.sigmoid(xs[te_m] @ w + b).cpu().numpy()
        out[wd] = pd.DataFrame(pred[dev], index=t.index[dev], columns=labels)
    return out


def _macro_auc(y, p):
    aucs = []
    for j in range(y.shape[1]):
        if 0 < y[:, j].sum() < len(y):
            aucs.append(roc_auc_score(y[:, j], p[:, j]))
        else:
            aucs.append(np.nan)
    return np.nanmean(aucs), aucs


def evaluate(pred, t, labels):
    """Scores OOF predictions: macro AUC vs gold (41 non-holdout verified studies) and vs LLM labels."""
    tt = t.loc[pred.index]
    g = tt.gold.values
    y_gold = tt.loc[g, [f"{c}_gold" for c in labels]].values
    gold_macro, gold_per = _macro_auc(y_gold, pred.values[g])
    y_llm = (tt[[f"{c}_llm" for c in labels]].values >= 0.5).astype(int)
    llm_macro, _ = _macro_auc(y_llm, pred.values)
    return {"gold_auc": gold_macro, "llm_auc": llm_macro, **{f"gold_{c}": a for c, a in zip(labels, gold_per)}}


def best_by_llm(results, t, labels):
    """Pick the weight decay by LLM-label AUC (never by gold) and return its scores."""
    scored = {wd: evaluate(p, t, labels) for wd, p in results.items()}
    wd = max(scored, key=lambda k: scored[k]["llm_auc"])
    return wd, scored[wd]
