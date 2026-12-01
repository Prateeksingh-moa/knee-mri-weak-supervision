"""Step 15: evidence-aware, image-guided refinement of the report labels (idea A).

Reports are an incomplete view of the image: findings are often not mentioned, hedged, or mislabelled by the
labellers. The image model sees the scan, so where the report evidence is weak its prediction should count more.

  1. Round 0: attention classifier (step 11 setup) trained on the report labels ONLY (no verified labels), 5-fold
     cross-fitting over the non-holdout studies -> out-of-fold image probability for every study.
  2. Calibrate the image score per finding (Platt scaling) on studies whose report EXPLICITLY states the finding
     (LLM v2 present / absent) -> a probability on the report-label scale. Still no verified labels.
  3. Refine: y = c * y_report + (1 - c) * p_image, where the trust c in the report is fixed in advance from the
     evidence type: explicit present/absent 0.9, not_mentioned 0.6, uncertain 0.3; -0.2 when NegEx explicitly
     contradicts the LLM.
  4. Round 1 (run separately with 11_attention_classifier.py --configs asl_refine_v2 asl_refine_ds): retrain
     on the refined labels, verified labels override as usual; 5-fold CV on dev41 + holdout.
Leakage: round 0 never sees verified labels and the holdout is never used, so refined labels carry no gold info.
Outputs in outputs/label_refine/: image_oof.csv, refined_<base>.csv, changes.csv, gold_eval.csv
"""
import argparse
import importlib

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.common import OUT, SPLITS, get_logger, gold_mask, label_cols, read_train
from src.feats import N_FOLDS

log = get_logger("refine")
mil = importlib.import_module("11_attention_classifier")
align = importlib.import_module("07_align")
DIR = OUT / "label_refine"
TRUST = {"present": 0.9, "absent": 0.9, "not_mentioned": 0.6, "uncertain": 0.3}
BASES = {"v2": ("llm_v2_graded", OUT / "llm_labels_v2" / "graded.csv"),
         "ds": ("ds_pooled", OUT / "label_fusion" / "posterior_ds_pooled.csv")}


def image_oof(win, s, dev, folds, args):
    """Out-of-fold image probabilities on all non-holdout studies, trained on report labels only."""
    cfg = dict(init="scratch", loss="asl", per_label=True)
    y = torch.tensor(s, device="cuda")
    w = torch.ones_like(y)
    preds = []
    for seed in range(args.seeds):
        pred = np.full(s.shape, np.nan, np.float32)
        for k in range(N_FOLDS):
            tr_ids = np.flatnonzero(dev & (folds != k))
            te_ids = np.flatnonzero(dev & (folds == k))
            pred[te_ids] = mil.predict(mil.train_fold(cfg, win, y, w, tr_ids, k, args, seed), win, te_ids)
        preds.append(pred)
        log.info("round 0 seed %d done", seed)
    return np.mean(preds, 0)


def calibrate(p, states, labels):
    """Per-finding Platt scaling of the image score on explicitly stated findings."""
    out = np.zeros_like(p)
    logit = np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1))
    for j, c in enumerate(labels):
        st = states[f"{c}__state"].values
        m = np.isin(st, ["present", "absent"]) & ~np.isnan(p[:, j])
        clf = LogisticRegression(C=1.0).fit(logit[m, j:j + 1], st[m] == "present")
        ok = ~np.isnan(p[:, j])
        out[ok, j] = clf.predict_proba(logit[ok, j:j + 1])[:, 1]
        out[~ok, j] = np.nan
    return out


def trust(states, negex, labels):
    c = np.stack([states[f"{l}__state"].map(TRUST).fillna(0.6).values for l in labels], 1)
    v2 = np.stack([states[f"{l}__state"].values for l in labels], 1)
    ng = np.stack([negex[l].values for l in labels], 1)
    contra = ((v2 == "present") & (ng == "absent")) | ((v2 == "absent") & (ng == "present")) \
        | ((v2 == "not_mentioned") & (ng == "present"))
    return np.clip(c - 0.2 * contra, 0.1, 1.0)


def macro_auc(y, p):
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone", default=mil.BACKBONE)
    args = ap.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)

    tr = read_train()
    labels = label_cols(tr)
    t = tr.set_index("StudyInstanceUID")
    ids = t.index
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[ids]
    dev, folds = ~sp.holdout.values, sp.fold.values
    gold = gold_mask(tr).values
    y_gold = np.nan_to_num(t[labels].values).astype(float)
    states = pd.read_csv(OUT / "llm_labels_v2" / "states.csv").set_index("StudyInstanceUID").loc[ids]
    negex = pd.read_csv(OUT / "negex_labels" / "states.csv").set_index("StudyInstanceUID").loc[ids]
    c = trust(states, negex, labels)
    win = align.Windows(args.backbone, t)
    masks = {"dev41": gold & dev}   # holdout studies get no image prediction (never trained on / scored here)

    rows, changes = [], []
    for key, (name, path) in BASES.items():
        s = pd.read_csv(path).set_index("StudyInstanceUID").loc[ids][labels].fillna(0).values.astype(np.float32)
        f_oof = DIR / f"image_oof_{key}.csv"
        if f_oof.exists():
            p = pd.read_csv(f_oof, index_col=0).loc[ids][labels].values
        else:
            p = image_oof(win, s, dev, folds, args)
            pd.DataFrame(p, index=ids, columns=labels).to_csv(f_oof)
        pc = calibrate(p, states, labels)
        ref = np.where(np.isnan(pc), s, c * s + (1 - c) * np.nan_to_num(pc))
        pd.DataFrame(ref, index=ids, columns=labels).to_csv(DIR / f"refined_{key}.csv")
        m = masks["dev41"]
        rows += [{"base": name, "labels": "report", "dev41_auc": macro_auc(y_gold[m], s[m])},
                 {"base": name, "labels": "image_oof (calibrated)", "dev41_auc": macro_auc(y_gold[m], pc[m])},
                 {"base": name, "labels": "refined", "dev41_auc": macro_auc(y_gold[m], ref[m])}]
        log.info("%s: %s", name, rows[-3:])
        # how much refinement moved the labels, per evidence type
        for st in TRUST:
            sel = np.stack([states[f"{l}__state"].values == st for l in labels], 1) & dev[:, None]
            d = (ref - s)[sel]
            changes.append({"base": name, "v2_state": st, "n": int(sel.sum()), "mean_change": d.mean(),
                            "frac_moved_gt_0.2": (np.abs(d) > 0.2).mean()})
    pd.DataFrame(rows).to_csv(DIR / "gold_eval.csv", index=False)
    pd.DataFrame(changes).to_csv(DIR / "changes.csv", index=False)
    log.info("\n%s\n%s", pd.DataFrame(rows).round(3).to_string(index=False),
             pd.DataFrame(changes).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
