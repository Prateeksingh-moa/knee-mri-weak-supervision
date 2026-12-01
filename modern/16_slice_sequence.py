"""Step 16: 2.5D + slice-sequence model (through-plane context) on the frozen window features.

The step-11 classifier treats every 3-slice window independently, so it cannot follow a thin structure (ACL,
meniscus, MCL, cartilage) from slice to slice. Here each series is kept as an ordered slice sequence:

  window features -> input MLP + plane / sequence / slice-position embeddings
  -> small transformer ACROSS THE SLICES OF EACH SERIES (through-plane context; residual)
  -> per-finding gated attention over all windows of the study -> 12 logits

Configs (same labels, loss, folds, seeds and evaluation as section 9 / asl_llm_v2_graded):
  slice_tf     slice-position embedding + 2-layer slice transformer
  pos_only     slice-position embedding, no transformer (ablation: is it context or just position?)
Training: up to --max_series random series per study, all their slices; evaluation: every series.
Writes outputs/results/slice_sequence.csv, per-config predictions and a per-finding comparison.
"""
import argparse
import importlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.common import OUT, SPLITS, get_logger, gold_mask, label_cols, read_train
from src.feats import N_FOLDS, load_features

log = get_logger("sliceseq")
mil = importlib.import_module("11_attention_classifier")
T = 32          # max slices per series in the cache
N_POS = 16      # slice-position bins (relative position within the series)


class SeriesWindows:
    """Window features arranged as (study, series, slice) on the GPU."""

    def __init__(self, model, t):
        feats, index = load_features(model)
        rows = np.flatnonzero(index.StudyInstanceUID.isin(t.index).values)
        index = index.iloc[rows].reset_index(drop=True)
        self.feats = feats[torch.as_tensor(rows, device="cuda")]
        del feats
        torch.cuda.empty_cache()
        self.dim = self.feats.shape[1]
        self.plane = torch.as_tensor(index.plane_id.values, device="cuda")
        self.seq = torch.as_tensor(index.seq_id.values, device="cuda")
        pos = index.slice_idx.values / np.maximum(index.n_slices.values - 1, 1)
        self.pos = torch.as_tensor(np.minimum((pos * N_POS).astype(int), N_POS - 1), device="cuda")
        ser = index.groupby("SeriesInstanceUID", sort=False).indices
        for s in list(ser)[:500]:
            assert (np.diff(ser[s]) == 1).all() and (np.diff(index.slice_idx.values[ser[s]]) > 0).all()
        ser_ids = {s: i for i, s in enumerate(ser)}
        self.ser_start = torch.as_tensor([ser[s][0] for s in ser], device="cuda")
        self.ser_count = torch.as_tensor([min(len(ser[s]), T) for s in ser], device="cuda")
        by_study = index.drop_duplicates("SeriesInstanceUID").groupby("StudyInstanceUID", sort=False)
        by_study = by_study.SeriesInstanceUID.apply(list)
        self.max_s = max(len(v) for v in by_study)
        tab = np.full((len(t.index), self.max_s), -1)
        for i, sid in enumerate(t.index):
            v = [ser_ids[s] for s in by_study[sid]]
            tab[i, :len(v)] = v
        self.study_ser = torch.as_tensor(tab, device="cuda")

    def batch(self, studies, max_series=None):
        ser = self.study_ser[studies]                                            # (B, S)
        if max_series:   # random subset of series (training)
            r = torch.rand(ser.shape, device="cuda").masked_fill(ser < 0, 2.0)
            ser = ser.gather(1, r.argsort(1)[:, :max_series])
        ok_s = ser >= 0
        ser = ser.clamp(min=0)
        ar = torch.arange(T, device="cuda")
        mask = ok_s[..., None] & (ar < self.ser_count[ser][..., None])            # (B, S, T)
        idx = (self.ser_start[ser][..., None] + ar).clamp(max=len(self.feats) - 1) * mask
        return self.feats[idx], self.plane[idx], self.seq[idx], self.pos[idx], mask


class SliceSeqMIL(nn.Module):
    def __init__(self, d_in, n_labels, d=512, layers=2, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout))
        self.plane, self.seqe, self.pos = nn.Embedding(3, d), nn.Embedding(3, d), nn.Embedding(N_POS, d)
        self.tf = None
        if layers:
            layer = nn.TransformerEncoderLayer(d, 8, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, layers)
        self.att_v, self.att_u = nn.Linear(d, 128), nn.Linear(d, 128)
        self.att_w = nn.Linear(128, n_labels)
        self.drop = nn.Dropout(dropout)
        self.head_w = nn.Parameter(torch.randn(n_labels, d) * 0.02)
        self.head_b = nn.Parameter(torch.zeros(n_labels))

    def forward(self, x, plane, seq, pos, mask):
        B, S, Tn, _ = x.shape
        h = self.inp(x.float()) + self.plane(plane) + self.seqe(seq) + self.pos(pos)     # (B, S, T, d)
        if self.tf is not None:
            hs, ms = h.reshape(B * S, Tn, -1), mask.reshape(B * S, Tn)
            live = ms.any(1)                                                          # skip padded series
            out = hs.clone()
            out[live] = self.tf(hs[live], src_key_padding_mask=~ms[live])
            h = out.reshape(B, S, Tn, -1)
        h, m = h.reshape(B, S * Tn, -1), mask.reshape(B, S * Tn)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))
        a = a.masked_fill(~m[..., None], -1e4).softmax(1)
        z = torch.einsum("bkl,bkd->bld", a, h)
        return (self.drop(z) * self.head_w).sum(-1) + self.head_b


CONFIGS = {"slice_tf": dict(layers=2), "pos_only": dict(layers=0)}


def train_fold(cfg, win, y, w, train_ids, args, seed):
    torch.manual_seed(seed)
    model = SliceSeqMIL(win.dim, y.shape[1], layers=cfg["layers"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = max(1, len(train_ids) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps * args.epochs, pct_start=0.1)
    ids = torch.as_tensor(train_ids, device="cuda")
    for ep in range(args.epochs):
        model.train()
        perm = ids[torch.randperm(len(ids), device="cuda")]
        for s in range(steps):
            b = perm[s * args.batch:(s + 1) * args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*win.batch(b, args.max_series)).float()
            loss = mil.asl_loss(logits, y[b], w[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict(model, win, ids, bs=16):
    out = []
    for i in range(0, len(ids), bs):
        b = torch.as_tensor(ids[i:i + bs], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(*win.batch(b)).float()).cpu())
    return torch.cat(out).numpy()


def per_finding(y, preds, labels):
    return {c: roc_auc_score(y[:, j], preds[:, j]) for j, c in enumerate(labels) if 0 < y[:, j].sum() < len(y)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--labels", default="llm_v2_graded")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_series", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gold_weight", type=float, default=2.0)
    ap.add_argument("--backbone", default=mil.BACKBONE)
    args = ap.parse_args()

    tr = read_train()
    labels = label_cols(tr)
    t = tr.set_index("StudyInstanceUID")
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[t.index]
    gold, dev = gold_mask(tr).values, ~sp.holdout.values
    y_gold = np.nan_to_num(t[labels].values).astype(np.float32)
    s = mil.load_sources(labels)[args.labels].loc[t.index].fillna(0).values.astype(np.float32)
    y = torch.tensor(np.where(gold[:, None], y_gold, s), device="cuda")
    w = torch.tensor(np.where(gold[:, None], args.gold_weight, 1.0) * np.ones_like(s), device="cuda")
    win = SeriesWindows(args.backbone, t)
    log.info("series per study <= %d; %d windows", win.max_s, len(win.feats))
    pdir = OUT / "results" / "mil_preds"
    hold_ids = np.flatnonzero(~dev)
    g = gold & dev

    rows, pf = [], {}
    base = f"asl_{args.labels}_{args.backbone}"
    b_dev = pd.read_csv(pdir / f"{base}.csv", index_col=0).loc[t.index[g]].values
    b_hold = pd.read_csv(pdir / f"{base}_holdout.csv", index_col=0).loc[t.index[hold_ids]].values
    pf["baseline (section 9)"] = per_finding(np.r_[y_gold[g], y_gold[hold_ids]], np.r_[b_dev, b_hold], labels)
    for name in args.configs:
        cfg = CONFIGS[name]
        seed_scores, preds_all, hold_all = [], [], []
        for seed in range(args.seeds):
            pred = np.full(s.shape, np.nan, np.float32)
            for k in range(N_FOLDS):
                tr_ids = np.flatnonzero(dev & (sp.fold.values != k))
                te_ids = np.flatnonzero(dev & (sp.fold.values == k))
                model = train_fold(cfg, win, y, w, tr_ids, args, seed)
                pred[te_ids] = predict(model, win, te_ids)
                hold_all.append(predict(model, win, hold_ids))
            seed_scores.append(mil.macro_auc(y_gold[g], pred[g]))
            preds_all.append(pred)
            log.info("%-9s seed %d: gold_auc %.3f", name, seed, seed_scores[-1])
        mean_pred, hold_pred = np.mean(preds_all, 0), np.mean(hold_all, 0)
        row = {"config": name, "labels": args.labels, "gold_auc_mean": np.mean(seed_scores),
               "gold_auc_sd": np.std(seed_scores), "gold_auc_seed_ensemble": mil.macro_auc(y_gold[g], mean_pred[g])}
        row["holdout_auc"], row["holdout_ci_lo"], row["holdout_ci_hi"] = mil.holdout_auc(y_gold[hold_ids], hold_pred)
        rows.append(row)
        pd.DataFrame(mean_pred[dev], index=t.index[dev], columns=labels).to_csv(pdir / f"{name}_{args.labels}.csv")
        pd.DataFrame(hold_pred, index=t.index[hold_ids], columns=labels).to_csv(
            pdir / f"{name}_{args.labels}_holdout.csv")
        pf[name] = per_finding(np.r_[y_gold[g], y_gold[hold_ids]], np.r_[mean_pred[g], hold_pred], labels)
        log.info("%-9s CV gold_auc %.3f ± %.3f | HOLDOUT %.3f [%.3f, %.3f]", name, row["gold_auc_mean"],
                 row["gold_auc_sd"], row["holdout_auc"], row["holdout_ci_lo"], row["holdout_ci_hi"])
        pd.DataFrame(rows).to_csv(OUT / "results" / "slice_sequence.csv", index=False)
        pd.DataFrame(pf).to_csv(OUT / "results" / "slice_sequence_per_finding.csv")
    log.info("\n%s\n\nper-finding AUC, all 58 verified (out-of-fold dev + holdout):\n%s",
             pd.DataFrame(rows).round(3).to_string(index=False), pd.DataFrame(pf).round(3).to_string())


if __name__ == "__main__":
    main()
