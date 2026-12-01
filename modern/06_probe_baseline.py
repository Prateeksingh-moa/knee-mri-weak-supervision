"""Step 6: no-alignment baseline. Frozen window features -> pooled study vector -> linear probe.

Pooling:  mean  = average of all windows of the study
          plane = concat(mean sagittal, mean coronal, mean axial)
Writes outputs/results/probe_baseline.csv (one row per backbone x pooling).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from src.common import OUT, get_logger
from src.feats import FEAT_DIR, best_by_llm, group_mean, load_features, probe, study_targets

log = get_logger("probe")


def study_vectors(model, t, pooling):
    feats, index = load_features(model)
    pos = pd.Series(np.arange(len(t)), index=t.index)
    keep = index.StudyInstanceUID.isin(pos.index).values
    feats, index = feats[torch.as_tensor(keep, device=feats.device)], index[keep]
    sid = pos[index.StudyInstanceUID].values
    if pooling == "mean":
        x = group_mean(feats, sid, len(t))
    else:
        x = group_mean(feats, sid * 3 + index.plane_id.values, len(t) * 3).view(len(t), -1)
    del feats
    torch.cuda.empty_cache()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="default: every finished feature set")
    args = ap.parse_args()
    models = args.models or sorted(p.name for p in FEAT_DIR.iterdir() if (p / "DONE").exists())

    t, labels = study_targets()
    log.info("studies %d, non-holdout %d, non-holdout gold %d", len(t), (~t.holdout).sum(),
             (t.gold & ~t.holdout).sum())
    rows = []
    for m in models:
        for pooling in ["mean", "plane"]:
            x = study_vectors(m, t, pooling)
            wd, s = best_by_llm(probe(x, t, labels), t, labels)
            rows.append({"model": m, "pooling": pooling, "wd": wd, **s})
            log.info("%-26s %-5s wd=%g  gold_auc=%.3f  llm_auc=%.3f", m, pooling, wd, s["gold_auc"], s["llm_auc"])
    res = pd.DataFrame(rows)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "results" / "probe_baseline.csv", index=False)
    log.info("\n%s", res[["model", "pooling", "wd", "gold_auc", "llm_auc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
