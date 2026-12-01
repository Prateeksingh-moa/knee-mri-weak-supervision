"""Step 12: fine-tune the best backbone end to end (last block) with the attention-MIL head.

Backbone RadImageNet ResNet-50 ([-1,1] input scaling); conv1..layer3 frozen (no grad), layer4 + MIL head trained.
Stage 1: MIL head trained on the stored frozen features (identical to frozen layer4 output) -> warm start.
Stage 2: layer4 + head fine-tuned on the cached volumes (random 3-slice windows per study, light augmentation).
Labels / loss: best setup of step 11 (per-finding attention, asymmetric loss; default LLM v2 graded labels).
Evaluation: 5-fold CV (pooled out-of-fold AUC on the 41 dev verified studies) + holdout (17 studies, mean of the
fold models). Writes outputs/results/finetune_<labels>.csv, predictions, checkpoints in FEAT_DIR/finetuned/.
"""
import argparse
import importlib
import time
from argparse import Namespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.common import CACHE_DIR, OUT, SPLITS, get_logger, gold_mask, label_cols, read_train
from src.feats import FEAT_DIR, N_FOLDS

log = get_logger("finetune")
mil = importlib.import_module("11_attention_classifier")
align = importlib.import_module("07_align")
extract = importlib.import_module("05_extract_features")
BACKBONE = "radimagenet_r50@pm1"


class StudyWindows(Dataset):
    """Item = k windows (uint8, 3x256x256) of one study + plane / sequence ids. k=None -> all windows."""

    def __init__(self, index, study_ids, k):
        self.groups = {s: g[["SeriesInstanceUID", "slice_idx", "n_slices", "plane_id", "seq_id"]].values
                       for s, g in index[index.StudyInstanceUID.isin(set(study_ids))].groupby("StudyInstanceUID")}
        self.ids, self.k = list(study_ids), k

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = self.ids[i]
        rows = self.groups[sid]
        if self.k is not None:
            rows = rows[np.random.randint(0, len(rows), self.k)]
        vols, wins = {}, []
        for series, c, n, _, _ in rows:
            if series not in vols:
                vols[series] = np.load(CACHE_DIR / sid / f"{series}.npy", mmap_mode="r")
            v = vols[series]
            idx = np.clip([c - 1, c, c + 1], 0, n - 1)
            wins.append(np.asarray(v[idx]))
        return (torch.from_numpy(np.stack(wins)), torch.as_tensor(rows[:, 3].astype(np.int64)),
                torch.as_tensor(rows[:, 4].astype(np.int64)), i)


def collate(batch):
    n = max(b[0].shape[0] for b in batch)
    x = torch.zeros(len(batch), n, 3, 256, 256, dtype=torch.uint8)
    plane = torch.zeros(len(batch), n, dtype=torch.long)
    seq = torch.zeros(len(batch), n, dtype=torch.long)
    mask = torch.zeros(len(batch), n, dtype=torch.bool)
    for j, (w, p, s, _) in enumerate(batch):
        x[j, :len(w)], plane[j, :len(w)], seq[j, :len(w)], mask[j, :len(w)] = w, p, s, True
    return x, plane, seq, mask, torch.as_tensor([b[3] for b in batch])


class Backbone(torch.nn.Module):
    """Frozen trunk + trainable tail; forward reproduces exactly the stored-feature extraction (step 5).
    radimagenet_r50@pm1: tail = layer4, input scaled to [-1, 1], global-average-pooled 2048-d.
    biomedclip_vitb16  : tail = last `vit_blocks` transformer blocks + final norm, CLIP normalisation, CLS 768-d."""

    def __init__(self, name, vit_blocks=2):
        super().__init__()
        self.name = name
        if name.startswith("radimagenet"):
            net, _, _ = extract.build_model("radimagenet_r50")
            self.trunk = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2,
                                             net.layer3)
            self.tail = net.layer4
            mean, std = (0.5,) * 3, (0.5,) * 3
        elif name == "biomedclip_vitb16":
            vit, (mean, std), _ = extract.build_model("biomedclip_vitb16")
            self.vit = vit
            n = len(vit.blocks)
            self.trunk = torch.nn.ModuleList(vit.blocks[:n - vit_blocks])
            self.tail = torch.nn.ModuleList(list(vit.blocks[n - vit_blocks:]) + [vit.norm])
        else:
            raise ValueError(name)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad = False
        for p in self.tail.parameters():
            p.requires_grad = True

    def frozen_eval(self):
        """Frozen parts and all normalisation statistics stay in eval mode (small batches)."""
        self.eval()
        for m in self.tail.modules():
            if not isinstance(m, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
                m.train()

    def forward(self, x_uint8, train):
        x = x_uint8.float().div_(255)
        if train:  # random scale crop + intensity jitter
            s = int(np.random.uniform(0.85, 1.0) * 256)
            oy, ox = np.random.randint(0, 256 - s + 1, 2)
            x = x[..., oy:oy + s, ox:ox + s]
            x = x * torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
        x = F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        if self.name.startswith("radimagenet"):
            with torch.no_grad():
                h = self.trunk(x)
            h = self.tail(h)
            return F.adaptive_avg_pool2d(h, 1).flatten(1)
        v = self.vit
        with torch.no_grad():
            h = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
            for blk in self.trunk:
                h = blk(h)
        for blk in self.tail:
            h = blk(h)
        return v.forward_head(h, pre_logits=True)  # pooled CLS, same as stored features


def run_model(backbone, head, batch, train, chunk=256):
    x, plane, seq, mask, _ = [b.cuda(non_blocking=True) if torch.is_tensor(b) else b for b in batch]
    B, K = x.shape[:2]
    flat = x.view(B * K, 3, 256, 256)[mask.view(-1)]
    feats = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(flat), chunk):
            feats.append(backbone(flat[i:i + chunk], train))
    f = torch.zeros(B * K, feats[0].shape[1], device="cuda", dtype=feats[0].dtype)
    f[mask.view(-1)] = torch.cat(feats)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return head(f.view(B, K, -1), plane, seq, mask).float()


@torch.no_grad()
def predict(backbone, head, index, ids, workers):
    backbone.eval(), head.eval()
    dl = DataLoader(StudyWindows(index, ids, None), batch_size=2, num_workers=workers, collate_fn=collate)
    out = np.zeros((len(ids), head.n_labels), np.float32)
    for batch in dl:
        out[batch[-1].numpy()] = torch.sigmoid(run_model(backbone, head, batch, train=False)).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="llm_v2_graded")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--studies_per_step", type=int, default=8)
    ap.add_argument("--windows", type=int, default=32)
    ap.add_argument("--lr_backbone", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    ap.add_argument("--backbone", default=BACKBONE, choices=[BACKBONE, "biomedclip_vitb16"])
    ap.add_argument("--vit_blocks", type=int, default=2, help="ViT: number of last blocks to fine-tune")
    ap.add_argument("--tag", default="", help="suffix for result / checkpoint names")
    ap.add_argument("--planes", nargs="+", choices=list(mil.PLANES), default=None,
                    help="plane ablation: use only these planes (default: all)")
    ap.add_argument("--max_train_studies", type=int, default=0, help="debug: subsample training studies")
    args = ap.parse_args()

    tr = read_train()
    labels = label_cols(tr)
    t = tr.set_index("StudyInstanceUID")
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[t.index]
    gold, dev = gold_mask(tr).values, ~sp.holdout.values
    y_gold = np.nan_to_num(t[labels].values).astype(np.float32)
    s = mil.load_sources(labels)[args.labels].loc[t.index].fillna(0).values.astype(np.float32)
    y = torch.tensor(np.where(gold[:, None], y_gold, s), device="cuda")
    w = torch.tensor(np.where(gold[:, None], 2.0, 1.0) * np.ones_like(s), device="cuda")
    index = pd.read_parquet(FEAT_DIR / "index.parquet")
    if args.planes is not None:
        index = index[index.plane_id.isin(mil.planes_ids(args.planes))]
    hold_ids = np.flatnonzero(~dev)
    cfg = mil.CONFIGS[f"asl_{args.labels}"]
    name = f"finetune_{args.labels}{args.tag}" + ("" if args.backbone == BACKBONE else f"_{args.backbone}")
    ck_dir = FEAT_DIR / "finetuned" / name
    ck_dir.mkdir(parents=True, exist_ok=True)

    oof = np.full(s.shape, np.nan, np.float32)
    hold_preds = []
    for k in args.folds:
        t0 = time.time()
        tr_ids = np.flatnonzero(dev & (sp.fold.values != k))
        te_ids = np.flatnonzero(dev & (sp.fold.values == k) & gold)  # verified studies of the fold
        if args.max_train_studies:
            tr_ids = np.random.default_rng(0).choice(tr_ids, args.max_train_studies, replace=False)

        # stage 1: head on stored frozen features
        win = align.Windows(args.backbone, t, mil.planes_ids(args.planes))
        head = mil.train_fold(cfg, win, y, w, tr_ids, k,
                              Namespace(lr=3e-4, batch=64, epochs=30, windows=64), seed=0)
        del win
        torch.cuda.empty_cache()

        # stage 2: fine-tune layer4 + head on images
        backbone = Backbone(args.backbone, args.vit_blocks).cuda()
        opt = torch.optim.AdamW([{"params": backbone.tail.parameters(), "lr": args.lr_backbone},
                                 {"params": head.parameters(), "lr": args.lr_head}], weight_decay=0.05)
        dl = DataLoader(StudyWindows(index, t.index[tr_ids], args.windows), batch_size=args.studies_per_step,
                        shuffle=True, num_workers=args.workers, collate_fn=collate, drop_last=True,
                        persistent_workers=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_backbone, args.lr_head],
                                                    total_steps=len(dl) * args.epochs, pct_start=0.1)
        for ep in range(args.epochs):
            backbone.frozen_eval()
            head.train()
            tot = 0.0
            for step, batch in enumerate(dl):
                b = torch.as_tensor(tr_ids[batch[-1].numpy()], device="cuda")
                logits = run_model(backbone, head, batch, train=True)
                loss = mil.asl_loss(logits, y[b], w[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item()
                if step % 100 == 0:
                    log.info("fold %d epoch %d step %d/%d loss %.4f (%.1f min)", k, ep, step, len(dl),
                             tot / (step + 1), (time.time() - t0) / 60)
        oof[te_ids] = predict(backbone, head, index, t.index[te_ids], args.workers)
        hold_preds.append(predict(backbone, head, index, t.index[hold_ids], args.workers))
        torch.save({"tail": backbone.tail.state_dict(), "head": head.state_dict(), "args": vars(args)},
                   ck_dir / f"fold{k}.pt")
        g = dev & gold & ~np.isnan(oof[:, 0])
        log.info("fold %d done in %.1f min; running CV gold AUC on %d studies: %.3f", k, (time.time() - t0) / 60,
                 g.sum(), mil.macro_auc(y_gold[g], oof[g]))
        del backbone, head, opt, dl
        torch.cuda.empty_cache()

    g = dev & gold
    hold = np.mean(hold_preds, 0)
    cv = mil.macro_auc(y_gold[g], oof[g]) if len(args.folds) == N_FOLDS else np.nan
    h, lo, hi = mil.holdout_auc(y_gold[hold_ids], hold)
    res = pd.DataFrame([{"model": name, "lr_backbone": args.lr_backbone, "backbone": args.backbone, "labels": args.labels,
                         "planes": "+".join(args.planes or mil.PLANES),
                         "cv_gold_auc": cv, "holdout_auc": h, "holdout_ci_lo": lo, "holdout_ci_hi": hi,
                         "epochs": args.epochs}])
    res.to_csv(OUT / "results" / f"{name}.csv", index=False)
    pd.DataFrame(oof[g], index=t.index[g], columns=labels).to_csv(OUT / "results" / "mil_preds" / f"{name}.csv")
    pd.DataFrame(hold, index=t.index[hold_ids], columns=labels).to_csv(
        OUT / "results" / "mil_preds" / f"{name}_holdout.csv")
    log.info("FINETUNE %s: CV gold AUC %.3f | HOLDOUT %.3f [%.3f, %.3f]", name, cv, h, lo, hi)


if __name__ == "__main__":
    main()
