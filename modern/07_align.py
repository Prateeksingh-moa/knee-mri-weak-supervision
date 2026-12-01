"""Step 7: image-report contrastive alignment on frozen window features (MedCLIP/CLIP-style).

Image side : window features (frozen backbone) -> LayerNorm+Linear(512) + plane/sequence embeddings
             -> gated attention pooling over all windows of the study -> study vector h (512)
             -> projection (256)
Text side  : English LLM summary -> frozen BiomedBERT (mean pooled, 768) -> MLP projection (256)
Loss       : symmetric InfoNCE with learnable temperature.

For every fold k a model is trained WITHOUT fold k (and without the holdout), then
  - retrieval image->report R@1 / R@10 is measured on fold k,
  - study vectors h of all studies feed the same linear probe as the baseline (06), so
    "aligned vs not aligned" is compared with identical evaluation.
Writes outputs/results/align_<model>.csv and FEAT_DIR/aligned/<model>/fold<k>.pt
"""
import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import LLM_DIR, OUT, get_logger
from src.feats import FEAT_DIR, N_FOLDS, best_by_llm, load_features, probe, study_targets

log = get_logger("align")
TEXT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


# ----------------------------------------------------------------------------- text
@torch.no_grad()
def text_embeddings(t):
    path = FEAT_DIR / "text_biomedbert.npy"
    if path.exists():
        return torch.from_numpy(np.load(path)).cuda()
    from transformers import AutoModel, AutoTokenizer
    summ = pd.read_csv(LLM_DIR / "summaries.csv").set_index("StudyInstanceUID")["summary"]
    texts = [str(summ.get(s, "")) if pd.notna(summ.get(s, "")) else "" for s in t.index]
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    enc = AutoModel.from_pretrained(TEXT_MODEL).cuda().eval().half()
    out = []
    for i in range(0, len(texts), 128):
        b = tok(texts[i:i + 128], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        h = enc(**b).last_hidden_state.float()
        m = b["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())
    emb = torch.cat(out).numpy()
    np.save(path, emb)
    log.info("text embeddings %s -> %s", emb.shape, path)
    return torch.from_numpy(emb).cuda()


# ----------------------------------------------------------------------------- model
class StudyEncoder(nn.Module):
    def __init__(self, d_in, d=512, d_out=256):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.1))
        self.plane = nn.Embedding(3, d)
        self.seq = nn.Embedding(3, d)
        self.att_v, self.att_u, self.att_w = nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1)
        self.proj = nn.Linear(d, d_out)

    def pool(self, x, plane, seq, mask):
        h = self.inp(x.float()) + self.plane(plane) + self.seq(seq)          # (B, K, d)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))).squeeze(-1)
        a = a.masked_fill(~mask, -1e4).softmax(-1)                          # (B, K)
        return (a.unsqueeze(-1) * h).sum(1), a                              # (B, d)

    def forward(self, x, plane, seq, mask):
        h, _ = self.pool(x, plane, seq, mask)
        return F.normalize(self.proj(h), dim=-1)


class TextHead(nn.Module):
    def __init__(self, d_in=768, d_out=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 512), nn.GELU(), nn.Linear(512, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


# ----------------------------------------------------------------------------- data on GPU
class Windows:
    """Per-study contiguous window rows of the feature matrix, aligned with t.index."""

    def __init__(self, model, t, planes=None):
        feats, index = load_features(model)
        keep = index.StudyInstanceUID.isin(t.index).values
        if planes is not None:  # plane ablation: keep only these plane ids (0 sagittal, 1 coronal, 2 axial)
            keep = keep & index.plane_id.isin(planes).values
        rows = np.flatnonzero(keep)
        self.feats = feats[torch.as_tensor(rows, device="cuda")]
        index = index.iloc[rows].reset_index(drop=True)
        del feats
        torch.cuda.empty_cache()
        self.plane = torch.as_tensor(index.plane_id.values, device="cuda")
        self.seq = torch.as_tensor(index.seq_id.values, device="cuda")
        g = index.groupby("StudyInstanceUID", sort=False).indices
        self.start = torch.as_tensor([g[s][0] for s in t.index], device="cuda")
        self.count = torch.as_tensor([len(g[s]) for s in t.index], device="cuda")
        assert all((np.diff(g[s]) == 1).all() for s in t.index[:200]), "study rows must be contiguous"
        self.dim = self.feats.shape[1]

    def sample(self, studies, k):
        """Random k windows per study (training)."""
        r = torch.rand(len(studies), k, device="cuda")
        idx = self.start[studies, None] + (r * self.count[studies, None]).long()
        mask = torch.ones_like(idx, dtype=torch.bool)
        return self.feats[idx], self.plane[idx], self.seq[idx], mask

    def full(self, studies):
        """All windows per study, padded (evaluation)."""
        n = int(self.count[studies].max())
        ar = torch.arange(n, device="cuda")
        mask = ar[None] < self.count[studies, None]
        idx = (self.start[studies, None] + ar[None]).clamp(max=len(self.feats) - 1) * mask
        return self.feats[idx], self.plane[idx], self.seq[idx], mask


# ----------------------------------------------------------------------------- train / eval
def train_fold(win, text, train_ids, args):
    torch.manual_seed(args.seed)
    img, txt = StudyEncoder(win.dim).cuda(), TextHead(text.shape[1]).cuda()
    scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device="cuda"))
    params = list(img.parameters()) + list(txt.parameters()) + [scale]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    steps_per_epoch = max(1, len(train_ids) // args.batch)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
    ids = torch.as_tensor(train_ids, device="cuda")
    for ep in range(args.epochs):
        perm = ids[torch.randperm(len(ids), device="cuda")]
        tot = 0.0
        for s in range(steps_per_epoch):
            b = perm[s * args.batch:(s + 1) * args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zi = img(*win.sample(b, args.windows))
                zt = txt(text[b])
                logits = scale.exp().clamp(max=100) * zi.float() @ zt.float().T
            tgt = torch.arange(len(b), device="cuda")
            loss = (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if ep % 10 == 0 or ep == args.epochs - 1:
            log.info("  epoch %d loss %.3f temp %.3f", ep, tot / steps_per_epoch, 1 / scale.exp().item())
    return img.eval(), txt.eval()


@torch.no_grad()
def embed(img, win, n, bs=64):
    hs, zs = [], []
    for i in range(0, n, bs):
        b = torch.arange(i, min(i + bs, n), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = img.pool(*win.full(b))
        hs.append(h.float())
        zs.append(F.normalize(img.proj(h.float()), dim=-1))
    return torch.cat(hs), torch.cat(zs)


@torch.no_grad()
def retrieval(zi, zt):
    sim = zi @ zt.T
    rank = (sim > sim.diag()[:, None]).sum(1)  # rank of the matching report
    return (rank < 1).float().mean().item(), (rank < 10).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["radimagenet_r50", "imagenet_r50", "biomedclip_vitb16", "dinov2_vitb14"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--windows", type=int, default=64, help="windows sampled per study per step")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t, labels = study_targets()
    text = text_embeddings(t)
    has_text = text.norm(dim=1).cpu().numpy() > 0
    dev = ~t.holdout.values
    (OUT / "results").mkdir(parents=True, exist_ok=True)

    for m in args.models:
        t0 = time.time()
        win = Windows(m, t)
        save_dir = FEAT_DIR / "aligned" / m
        save_dir.mkdir(parents=True, exist_ok=True)
        fold_h, rets = {}, []
        for k in range(N_FOLDS):
            train_ids = np.flatnonzero(dev & (t.fold.values != k) & has_text)
            log.info("%s fold %d: training on %d studies", m, k, len(train_ids))
            img, txt = train_fold(win, text, train_ids, args)
            h, zi = embed(img, win, len(t))
            te = np.flatnonzero(dev & (t.fold.values == k))
            zt = txt(text[torch.as_tensor(te, device="cuda")])
            r1, r10 = retrieval(zi[te], zt)
            rets.append((r1, r10))
            log.info("%s fold %d: retrieval R@1 %.3f R@10 %.3f (chance R@1 %.4f, n=%d)", m, k, r1, r10, 1 / len(te), len(te))
            fold_h[k] = h
            torch.save({"img": img.state_dict(), "txt": txt.state_dict(), "args": vars(args)}, save_dir / f"fold{k}.pt")
        wd, s = best_by_llm(probe(None, t, labels, fold_x=fold_h), t, labels)
        r1, r10 = np.mean(rets, 0)
        row = {"model": m, "wd": wd, "R@1": r1, "R@10": r10, **s, "minutes": (time.time() - t0) / 60}
        pd.DataFrame([row]).to_csv(OUT / "results" / f"align_{m}.csv", index=False)
        log.info("%s ALIGNED: gold_auc=%.3f llm_auc=%.3f R@1=%.3f R@10=%.3f (%.1f min)",
                 m, s["gold_auc"], s["llm_auc"], r1, r10, row["minutes"])
        del win, fold_h
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
