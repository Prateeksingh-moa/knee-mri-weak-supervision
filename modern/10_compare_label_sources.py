"""Step 10 (RQ1): compare report-label sources (a) directly vs verified labels and (b) as training targets
for the image model.

Sources: llm_v1, llm_v2 (binary), llm_v2_graded, negex+tfidf, ensemble = mean(llm_v2_graded, negex+tfidf).
(b) Same frozen RadImageNet [-1,1] mean-pooled study features and the same 5-fold linear probe as step 6;
    only the training target changes (soft target = the source's score; verified label where available).
    Scored against the verified labels of the 41 non-holdout studies (out-of-fold).
Writes outputs/results/label_sources.csv
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.common import LLM_DIR, OUT, SPLITS, get_logger, gold_mask, label_cols, read_train
from src.feats import N_FOLDS, fit_logreg

log = get_logger("labelsrc")
probe_mod = __import__("06_probe_baseline")


def sources(labels):
    rd = lambda p: pd.read_csv(p).set_index("StudyInstanceUID")[labels]
    s = {"llm_v1": rd(LLM_DIR / "soft_labels.csv"),
         "llm_v2": rd(OUT / "llm_labels_v2" / "soft_labels.csv"),
         "llm_v2_graded": rd(OUT / "llm_labels_v2" / "graded.csv"),
         "negex+tfidf": rd(OUT / "negex_labels" / "combined.csv")}
    s["ensemble"] = (s["llm_v2_graded"] + s["negex+tfidf"].loc[s["llm_v2_graded"].index]) / 2
    return s


def macro_auc(y, p):
    a = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean(a)), a


def main():
    tr = read_train()
    labels = label_cols(tr)
    t = tr.set_index("StudyInstanceUID")
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[t.index]
    gold = gold_mask(tr).values
    dev = ~sp.holdout.values
    dev_gold = gold & dev
    y_gold = t[labels].values
    src = sources(labels)

    # study features (same as step 6, RadImageNet [-1,1], mean pooling)
    tt = pd.DataFrame(index=t.index)
    x = probe_mod.study_vectors("radimagenet_r50@pm1", tt, "mean")

    rows = []
    for name, s in src.items():
        s = s.loc[t.index].fillna(0).values.astype(np.float32)
        direct, _ = macro_auc(y_gold[dev_gold], s[dev_gold])
        for target in ["soft", "hard"]:
            tgt = s if target == "soft" else (s >= 0.5).astype(np.float32)
            tgt = np.where(gold[:, None], np.nan_to_num(y_gold), tgt)  # verified label where available
            yt = torch.tensor(tgt, device="cuda")
            best = None
            for wd in (1e-3, 1e-2, 1e-1):
                pred = np.full(tgt.shape, np.nan, np.float32)
                for k in range(N_FOLDS):
                    trm = dev & (sp.fold.values != k)
                    tem = dev & (sp.fold.values == k)
                    mu, sd = x[trm].mean(0), x[trm].std(0) + 1e-6
                    xs = (x - mu) / sd
                    w, b = fit_logreg(xs[trm], yt[trm], wd)
                    pred[tem] = torch.sigmoid(xs[tem] @ w + b).cpu().numpy()
                # select weight decay by agreement with the source's own labels (never by verified labels)
                own = macro_auc((s[dev] >= 0.5).astype(int), pred[dev])[0]
                if best is None or own > best[0]:
                    best = (own, wd, pred)
            img_gold, _ = macro_auc(y_gold[dev_gold], best[2][dev_gold])
            rows.append({"source": name, "target": target, "label_auc_vs_verified": direct,
                         "image_model_auc_vs_verified": img_gold, "wd": best[1]})
            log.info("%-14s %-4s labels %.3f | image model %.3f (wd %g)", name, target, direct, img_gold, best[1])
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results" / "label_sources.csv", index=False)
    log.info("\n%s", res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
