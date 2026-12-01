"""Step 8: label-efficiency curve - does image-report alignment help when labels are scarce?

For each backbone, fold k and label fraction f (3 random draws), a linear probe is trained on a random
fraction f of the fold's training studies and evaluated on fold k, on two inputs:
  baseline : mean-pooled frozen window features (as in 06)
  aligned  : attention-pooled study vector from the alignment model trained without fold k (07)
The alignment models use every training study's report (reports are unlabelled text, always available);
only the number of labelled studies changes. Weight decay is picked per (input, fraction) by LLM-label AUC.
Writes outputs/results/label_efficiency.csv (+ _summary.csv).
"""
import argparse
import importlib

import numpy as np
import pandas as pd
import torch

from src.common import OUT, get_logger
from src.feats import FEAT_DIR, N_FOLDS, evaluate, fit_logreg, group_mean, study_targets, train_targets

log = get_logger("labeff")
align = importlib.import_module("07_align")
FRACTIONS = [0.01, 0.02, 0.05, 0.1, 0.25, 1.0]
WDS = [1e-3, 1e-2, 1e-1, 1.0]


def baseline_vectors(win, n):
    """Mean of all windows per study. Rows of win.feats are contiguous per study, studies in row order."""
    order = torch.argsort(win.start)
    row_study = torch.repeat_interleave(order, win.count[order])
    assert len(row_study) == len(win.feats)
    return group_mean(win.feats, row_study.cpu().numpy(), n)


def aligned_vectors(model, win, n):
    out = {}
    for k in range(N_FOLDS):
        ck = torch.load(FEAT_DIR / "aligned" / model / f"fold{k}.pt", map_location="cuda", weights_only=True)
        img = align.StudyEncoder(win.dim).cuda()
        img.load_state_dict(ck["img"])
        out[k], _ = align.embed(img.eval(), win, n)
    return out


def run_probe(x_by_fold, t, labels, y, frac, seed):
    """OOF predictions on non-holdout studies with a fraction of labelled training studies."""
    dev = ~t.holdout.values
    preds = {wd: np.full((len(t), len(labels)), np.nan, np.float32) for wd in WDS}
    rng = np.random.default_rng(seed)
    for k in range(N_FOLDS):
        x = x_by_fold[k]
        pool = np.flatnonzero(dev & (t.fold.values != k))
        n_lab = max(8, int(round(frac * len(pool))))
        tr = rng.choice(pool, n_lab, replace=False) if frac < 1 else pool
        te = np.flatnonzero(dev & (t.fold.values == k))
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        xs = (x - mu) / sd
        for wd in WDS:
            w, b = fit_logreg(xs[tr], y[tr], wd)
            preds[wd][te] = torch.sigmoid(xs[te] @ w + b).cpu().numpy()
    return {wd: pd.DataFrame(p[dev], index=t.index[dev], columns=labels) for wd, p in preds.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["radimagenet_r50@pm1", "imagenet_r50", "biomedclip_vitb16", "dinov2_vitb14"])
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    t, labels = study_targets()
    y = torch.tensor(train_targets(t, labels), device="cuda")
    rows = []
    for m in args.models:
        win = align.Windows(m, t)
        base = baseline_vectors(win, len(t))
        inputs = {"baseline": {k: base for k in range(N_FOLDS)}, "aligned": aligned_vectors(m, win, len(t))}
        del win
        torch.cuda.empty_cache()
        for frac in FRACTIONS:
            for kind, xk in inputs.items():
                for seed in range(args.seeds if frac < 1 else 1):
                    res = {wd: evaluate(p, t, labels) for wd, p in run_probe(xk, t, labels, y, frac, seed).items()}
                    wd = max(res, key=lambda w: res[w]["llm_auc"])
                    rows.append({"model": m, "input": kind, "fraction": frac, "seed": seed, "wd": wd,
                                 "gold_auc": res[wd]["gold_auc"], "llm_auc": res[wd]["llm_auc"]})
                r = pd.DataFrame(rows)
                r = r[(r.model == m) & (r.input == kind) & (r.fraction == frac)]
                log.info("%-20s %-8s frac=%.2f  llm_auc=%.3f±%.3f  gold_auc=%.3f±%.3f", m, kind, frac,
                         r.llm_auc.mean(), r.llm_auc.std(), r.gold_auc.mean(), r.gold_auc.std())
        pd.DataFrame(rows).to_csv(OUT / "results" / "label_efficiency.csv", index=False)

    df = pd.DataFrame(rows)
    summ = df.groupby(["model", "fraction", "input"])[["llm_auc", "gold_auc"]].agg(["mean", "std"]).round(3)
    summ.to_csv(OUT / "results" / "label_efficiency_summary.csv")
    log.info("\n%s", summ.to_string())


if __name__ == "__main__":
    main()
