"""Step 11: trained attention-MIL classifier (5-fold CV on the dev studies + holdout test) on frozen window features (the downstream predictor).

Study = bag of window features (+ plane / sequence embeddings). Per-finding gated attention (12 heads, so every
finding learns its own slices / views) -> per-finding linear head -> 12 logits.
Targets: soft report labels (default: ensemble of LLM v2 graded and NegEx+TF-IDF); verified labels replace them
for verified training studies (weight x2). Holdout studies are never used.

Configs (each: 5 folds x seeds, out-of-fold predictions):
  scratch_bce       random init, BCE
  aligned_bce       input/plane/seq/attention layers initialised from the image-report alignment model (step 7)
  scratch_asl       asymmetric loss (gamma- = 2, clip 0.05)
  shared_att        a single attention head shared by all findings (ablation)
  llmv1_labels      as scratch_bce but trained on LLM v1 labels
Score: macro AUC vs the 41 non-holdout verified studies (pooled out-of-fold) + AUC vs the source labels on all
non-holdout studies. Writes outputs/results/attention_classifier.csv and per-config OOF predictions.
"""
import argparse
import importlib
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.common import LLM_DIR, OUT, SPLITS, get_logger, gold_mask, label_cols, read_train, text_col
from src.feats import FEAT_DIR, N_FOLDS
from src.data import PLANES

log = get_logger("mil")
align = importlib.import_module("07_align")
BACKBONE = "radimagenet_r50@pm1"


class MIL(nn.Module):
    def __init__(self, d_in, n_labels, d=512, per_label=True, dropout=0.2, pool="attention"):
        super().__init__()
        self.pool = pool  # ablation: "attention" (default), "mean" or "max" over windows
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout))
        self.plane, self.seq = nn.Embedding(3, d), nn.Embedding(3, d)
        self.att_v, self.att_u = nn.Linear(d, 128), nn.Linear(d, 128)
        self.att_w = nn.Linear(128, n_labels if per_label else 1)
        self.drop = nn.Dropout(dropout)
        self.head_w = nn.Parameter(torch.randn(n_labels, d) * 0.02)
        self.head_b = nn.Parameter(torch.zeros(n_labels))
        self.n_labels = n_labels

    def forward(self, x, plane, seq, mask, return_att=False):
        h = self.inp(x.float()) + self.plane(plane) + self.seq(seq)                     # (B, K, d)
        if self.pool == "max":
            z = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values                  # (B, d)
            z = z.unsqueeze(1).expand(-1, self.n_labels, -1)
            a = None
        else:
            if self.pool == "mean":
                a = (mask.float() / mask.sum(1, keepdim=True).clamp(min=1)).unsqueeze(-1).to(h.dtype)
            else:
                a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))  # (B, K, L or 1)
                a = a.masked_fill(~mask.unsqueeze(-1), -1e4).softmax(1)
            a = a.expand(-1, -1, self.n_labels)
            z = torch.einsum("bkl,bkd->bld", a, h)                                       # (B, L, d)
        logits = (self.drop(z) * self.head_w).sum(-1) + self.head_b
        return (logits, a) if return_att else logits

    def init_from_alignment(self, ck):
        sd = {k: v for k, v in ck.items() if k.split(".")[0] in ("inp", "plane", "seq", "att_v", "att_u")}
        self.load_state_dict(sd, strict=False)


def asl_loss(logits, y, w, gamma_neg=2.0, clip=0.05):
    p = torch.sigmoid(logits)
    p_m = (p - clip).clamp(min=0)
    pos = y * F.logsigmoid(logits)
    neg = (1 - y) * (p_m ** gamma_neg) * torch.log((1 - p_m).clamp(min=1e-6))
    return -(w * (pos + neg)).sum() / w.sum().clamp(min=1)


def load_sources(labels):
    rd = lambda p: pd.read_csv(p).set_index("StudyInstanceUID")[labels]
    g = rd(OUT / "llm_labels_v2" / "graded.csv")
    n = rd(OUT / "negex_labels" / "combined.csv").loc[g.index]
    st = pd.read_csv(OUT / "negex_labels" / "states.csv").set_index("StudyInstanceUID")[labels]
    src = {"negex_explicit": st.apply(lambda c: c.map({"present": 1.0, "absent": 0.0})),  # NaN = not used
           "ensemble": (g + n) / 2, "llm_v1": rd(LLM_DIR / "soft_labels.csv"), "llm_v2_graded": g, "negex": n}
    for v in ("ds_lang", "ds_pooled"):   # Dawid-Skene fused labels (step 14)
        f = OUT / "label_fusion" / f"posterior_{v}.csv"
        if f.exists():
            src[v] = rd(f)
    for v in ("v2", "ds"):   # image-guided refined labels (step 15)
        f = OUT / "label_refine" / f"refined_{v}.csv"
        if f.exists():
            src[f"refine_{v}"] = rd(f)
    return src


def train_fold(cfg, win, y, w, train_ids, k, args, seed):
    torch.manual_seed(seed)
    model = MIL(win.dim, y.shape[1], per_label=cfg["per_label"], pool=getattr(args, "pool", "attention")).cuda()
    if cfg["init"] == "aligned":
        ck = torch.load(FEAT_DIR / "aligned" / args.backbone / f"fold{k}.pt", map_location="cuda", weights_only=True)
        model.init_from_alignment(ck["img"])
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
                logits = model(*win.sample(b, args.windows)).float()
            if cfg["loss"] == "asl":
                loss = asl_loss(logits, y[b], w[b])
            else:
                loss = (F.binary_cross_entropy_with_logits(logits, y[b], reduction="none") * w[b]).sum() / w[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict(model, win, ids, bs=64):
    out = []
    for i in range(0, len(ids), bs):
        b = torch.as_tensor(ids[i:i + bs], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(*win.full(b)).float()).cpu())
    return torch.cat(out).numpy()


def holdout_auc(y, p, n_boot=2000):
    """Macro AUC on the holdout + 95% bootstrap CI (findings with one class in a resample are skipped)."""
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        a = [roc_auc_score(y[i, j], p[i, j]) for j in range(y.shape[1]) if 0 < y[i, j].sum() < len(i)]
        boots.append(np.mean(a))
    return macro_auc(y, p), *np.percentile(boots, [2.5, 97.5])


def macro_auc(y, p):
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]))


CONFIGS = {
    "scratch_bce": dict(init="scratch", loss="bce", per_label=True, labels="ensemble"),
    "aligned_bce": dict(init="aligned", loss="bce", per_label=True, labels="ensemble"),
    "scratch_asl": dict(init="scratch", loss="asl", per_label=True, labels="ensemble"),
    "shared_att": dict(init="scratch", loss="bce", per_label=False, labels="ensemble"),
    "llmv1_labels": dict(init="scratch", loss="bce", per_label=True, labels="llm_v1"),
    # label-source comparison with the best setup (per-finding attention + asymmetric loss)
    "asl_llm_v2_graded": dict(init="scratch", loss="asl", per_label=True, labels="llm_v2_graded"),
    "asl_negex": dict(init="scratch", loss="asl", per_label=True, labels="negex"),
    # same supervision as the classical radiomics baseline: NegEx explicit present=1 / absent=0 only
    # (uncertain / not mentioned get weight 0), verified studies NOT used for training
    "asl_negex_explicit": dict(init="scratch", loss="asl", per_label=True, labels="negex_explicit",
                               mask_missing=True, gold_train=False),
    "asl_ensemble": dict(init="scratch", loss="asl", per_label=True, labels="ensemble"),
    "asl_llm_v1": dict(init="scratch", loss="asl", per_label=True, labels="llm_v1"),
    "asl_ds_lang": dict(init="scratch", loss="asl", per_label=True, labels="ds_lang"),
    "asl_ds_pooled": dict(init="scratch", loss="asl", per_label=True, labels="ds_pooled"),
    "asl_refine_v2": dict(init="scratch", loss="asl", per_label=True, labels="refine_v2"),
    "asl_refine_ds": dict(init="scratch", loss="asl", per_label=True, labels="refine_ds"),
}


def planes_ids(names):
    return None if names is None else [PLANES[n] for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gold_weight", type=float, default=2.0)
    ap.add_argument("--out", default="attention_classifier", help="results file stem")
    ap.add_argument("--backbone", default=BACKBONE, help="feature set in FEAT_DIR")
    ap.add_argument("--planes", nargs="+", choices=list(PLANES), default=None,
                    help="plane ablation: use only these planes (default: all)")
    ap.add_argument("--pool", default="attention", choices=["attention", "mean", "max"],
                    help="ablation: how window features are pooled per study")
    ap.add_argument("--train_subset", default="all", choices=["all", "en", "matched_en"],
                    help="ablation: train only on English-report studies (en) or on a random all-language subset "
                         "of the same size per fold (matched_en); evaluation is unchanged")
    args = ap.parse_args()
    ptag = "" if args.planes is None else "_" + "+".join(args.planes)
    ptag += "" if args.pool == "attention" else f"_pool-{args.pool}"
    ptag += "" if args.train_subset == "all" else f"_train-{args.train_subset}"

    tr = read_train()
    labels = label_cols(tr)
    t = tr.set_index("StudyInstanceUID")
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[t.index]
    gold, dev = gold_mask(tr).values, ~sp.holdout.values
    y_gold = np.nan_to_num(t[labels].values).astype(np.float32)
    src = load_sources(labels)
    is_en = np.ones(len(t), bool)
    if args.train_subset != "all":
        from src.lang import detect
        is_en = tr[text_col(tr)].map(detect).values == "en"
    win = align.Windows(args.backbone, t, planes_ids(args.planes))
    (OUT / "results" / "mil_preds").mkdir(parents=True, exist_ok=True)

    rows = []
    for name in args.configs:
        cfg = CONFIGS[name]
        raw = src[cfg["labels"]].loc[t.index]
        s = raw.fillna(0).values.astype(np.float32)
        if cfg.get("gold_train", True):
            y = torch.tensor(np.where(gold[:, None], y_gold, s), device="cuda")
            w_np = np.where(gold[:, None], args.gold_weight, 1.0) * np.ones_like(s)
        else:  # verified studies excluded from training (weight 0); still evaluated out-of-fold
            y = torch.tensor(s, device="cuda")
            w_np = np.where(gold[:, None], 0.0, 1.0) * np.ones_like(s)
        if cfg.get("mask_missing", False):
            w_np = w_np * raw.notna().values
            log.info("%s: trainable (study, finding) pairs %d of %d", name, int((w_np > 0).sum()), w_np.size)
        w = torch.tensor(w_np.astype(np.float32), device="cuda")
        seed_scores, preds_all, hold_all = [], [], []
        hold_ids = np.flatnonzero(~dev)
        for seed in range(args.seeds):
            pred = np.full(s.shape, np.nan, np.float32)
            for k in range(N_FOLDS):
                tr_ids = np.flatnonzero(dev & (sp.fold.values != k))
                if args.train_subset == "en":
                    tr_ids = tr_ids[is_en[tr_ids]]
                elif args.train_subset == "matched_en":
                    n_en = int(is_en[tr_ids].sum())
                    tr_ids = np.sort(np.random.default_rng(100 * seed + k).choice(tr_ids, n_en, replace=False))
                if seed == 0:
                    log.info("fold %d: %d training studies (%d verified)", k, len(tr_ids), int(gold[tr_ids].sum()))
                te_ids = np.flatnonzero(dev & (sp.fold.values == k))
                model = train_fold(cfg, win, y, w, tr_ids, k, args, seed)
                pred[te_ids] = predict(model, win, te_ids)
                hold_all.append(predict(model, win, hold_ids))  # every fold model scores the untouched holdout
            g = gold & dev
            seed_scores.append((macro_auc(y_gold[g], pred[g]), macro_auc((s[dev] >= 0.5).astype(int), pred[dev])))
            preds_all.append(pred)
            log.info("%-13s seed %d: gold_auc %.3f  source_auc %.3f", name, seed, *seed_scores[-1])
        mean_pred = np.mean(preds_all, 0)
        g = gold & dev
        sc = np.array(seed_scores)
        row = {"config": name, "backbone": args.backbone, "planes": "+".join(args.planes or PLANES),
               "pool": args.pool, "train_subset": args.train_subset, **{k: str(v) for k, v in cfg.items()},
               "gold_auc_mean": sc[:, 0].mean(), "gold_auc_sd": sc[:, 0].std(),
               "gold_auc_seed_ensemble": macro_auc(y_gold[g], mean_pred[g]),
               "source_auc_mean": sc[:, 1].mean()}
        hold_pred = np.mean(hold_all, 0)
        row["holdout_auc"], row["holdout_ci_lo"], row["holdout_ci_hi"] = holdout_auc(y_gold[hold_ids], hold_pred)
        pd.DataFrame(hold_pred, index=t.index[hold_ids], columns=labels).to_csv(
            OUT / "results" / "mil_preds" / f"{name}_{args.backbone}{ptag}_holdout.csv")
        rows.append(row)
        pd.DataFrame(mean_pred[dev], index=t.index[dev], columns=labels).to_csv(
            OUT / "results" / "mil_preds" / f"{name}_{args.backbone}{ptag}.csv")
        log.info("%-13s CV gold_auc %.3f ± %.3f | seed-ensemble %.3f | source_auc %.3f | HOLDOUT %.3f [%.3f, %.3f]",
                 name, row["gold_auc_mean"], row["gold_auc_sd"], row["gold_auc_seed_ensemble"],
                 row["source_auc_mean"], row["holdout_auc"], row["holdout_ci_lo"], row["holdout_ci_hi"])
        pd.DataFrame(rows).to_csv(OUT / "results" / f"{args.out}.csv", index=False)
    log.info("\n%s", pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
