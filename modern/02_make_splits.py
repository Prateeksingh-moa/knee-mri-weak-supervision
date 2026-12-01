"""Step 2: study-level split shared by both tracks.

- holdout: ~30% of the verified (gold) studies, never used for training or model selection.
- fold 0-4: every other study (gold and report-only), gold studies spread evenly across folds
  so each fold has verified labels to compute AUC on.
Gold assignment is stratified on label count so rare/positive-heavy studies are balanced.
"""
import numpy as np
import pandas as pd

from src.common import OUT, SPLITS, get_logger, gold_mask, label_cols, read_train

log = get_logger("splits")
SEED, N_FOLDS, HOLDOUT_FRAC = 42, 5, 0.3


def main():
    tr = read_train()
    labels = label_cols(tr)
    gold = gold_mask(tr)
    rng = np.random.default_rng(SEED)

    df = tr[["StudyInstanceUID"]].copy()
    df["gold"] = gold.values
    df["holdout"] = False
    df["fold"] = -1

    # gold: sort by number of positives (ties random) and deal round-robin into holdout + folds
    g = tr.loc[gold, ["StudyInstanceUID"] + labels].copy()
    g["npos"] = g[labels].sum(axis=1) + rng.random(len(g)) * 0.1
    g = g.sort_values("npos").reset_index(drop=True)
    n_hold = int(round(HOLDOUT_FRAC * len(g)))
    step = len(g) / max(n_hold, 1)
    hold_idx = set(int(i * step) for i in range(n_hold))
    hold_ids = set(g.loc[sorted(hold_idx), "StudyInstanceUID"])
    rest = g[~g.StudyInstanceUID.isin(hold_ids)].reset_index(drop=True)
    gold_fold = {sid: i % N_FOLDS for i, sid in enumerate(rest.StudyInstanceUID)}

    df.loc[df.StudyInstanceUID.isin(hold_ids), "holdout"] = True
    m = df.StudyInstanceUID.isin(gold_fold)
    df.loc[m, "fold"] = df.loc[m, "StudyInstanceUID"].map(gold_fold)
    other = (~df.gold).values
    df.loc[other, "fold"] = rng.permutation(np.arange(other.sum()) % N_FOLDS)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLITS, index=False)
    log.info("studies=%d gold=%d holdout=%d", len(df), df.gold.sum(), df.holdout.sum())
    log.info("per-fold counts (all / gold):\n%s",
             df[~df.holdout].groupby("fold").agg(n=("gold", "size"), gold=("gold", "sum")))


if __name__ == "__main__":
    main()
