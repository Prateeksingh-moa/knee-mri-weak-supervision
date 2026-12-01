"""Step 13: evaluation of the best model (RadImageNet ResNet-50, layer4 fine-tuned, LLM v2 graded labels).

Parts (--parts):
  calibration : temperature scaling fitted on the 41 dev out-of-fold predictions; ECE / Brier / NLL before and after
                on dev (fit set, optimistic) and on the 17 holdout studies; reliability diagram.
  attention   : per-finding attention mass by plane / sequence / slice position on held-out-fold studies, relative
                to how often each plane occurs (enrichment); heatmap.
  gradcam     : Grad-CAM (layer4) on the most-attended windows of verified-positive holdout studies.
  profile     : inference latency / peak GPU memory / parameter counts, plus logged training & preprocessing costs.
Outputs: outputs/results/eval_*.csv / .png
"""
import argparse
import importlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap

from src.common import OUT, SPLITS, get_logger, gold_mask, label_cols, read_train
from src.feats import FEAT_DIR, N_FOLDS

log = get_logger("eval")
ft = importlib.import_module("12_finetune")
mil = importlib.import_module("11_attention_classifier")
RUN = "finetune_llm_v2_graded_lr1e-4_ep8"
R = OUT / "results"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
PLANES = ["sagittal", "coronal", "axial"]
SEQS = ["non-fluid", "fluid", "fluid fat-sat"]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def load_fold_model(k, labels):
    ck = torch.load(FEAT_DIR / "finetuned" / RUN / f"fold{k}.pt", map_location="cuda", weights_only=True)
    bb = ft.Backbone("radimagenet_r50@pm1").cuda()
    bb.tail.load_state_dict(ck.get("tail", ck.get("layer4")))
    head = mil.MIL(2048, len(labels), per_label=True).cuda()
    head.load_state_dict(ck["head"])
    return bb.eval(), head.eval()


def setup():
    tr = read_train()
    labels = label_cols(tr)
    t = tr.set_index("StudyInstanceUID")
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[t.index]
    return tr, t, labels, sp, gold_mask(tr).values


# ----------------------------------------------------------------------------- calibration
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"ECE": ece(y, p), "Brier": np.mean((p - y) ** 2), "NLL": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))}


def calibration():
    tr, t, labels, sp, gold = setup()
    dev = pd.read_csv(R / "mil_preds" / f"{RUN}.csv", index_col=0)
    hold = pd.read_csv(R / "mil_preds" / f"{RUN}_holdout.csv", index_col=0)
    yd, pd_ = t.loc[dev.index, labels].values.ravel(), dev[labels].values.ravel()
    yh, ph = t.loc[hold.index, labels].values.ravel(), hold[labels].values.ravel()
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    # one temperature + one bias for all findings (492 dev pairs; per-finding fits would overfit 41 studies)
    zt = torch.tensor(logit(pd_)), torch.tensor(yd, dtype=torch.float64)
    a = torch.zeros(1, dtype=torch.float64, requires_grad=True)   # log temperature
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(zt[0] / a.exp() + b, zt[1])
        loss.backward()
        return loss

    opt.step(closure)
    T, B = a.exp().item(), b.item()
    cal = lambda p: 1 / (1 + np.exp(-(logit(p) / T + B)))
    rows = []
    for subset, y, p in [("dev41 (fit set)", yd, pd_), ("holdout17", yh, ph)]:
        rows.append({"subset": subset, "calibration": "none", **metrics(y, p)})
        rows.append({"subset": subset, "calibration": f"temperature T={T:.2f}, bias={B:.2f}", **metrics(y, cal(p))})
    res = pd.DataFrame(rows)
    res.to_csv(R / "eval_calibration.csv", index=False)
    log.info("calibration:\n%s", res.round(3).to_string(index=False))
    log.info("mean predicted prob %.3f vs verified prevalence %.3f (dev); LLM-label prevalence on all studies %.3f",
             pd_.mean(), yd.mean(), (mil.load_sources(labels)["llm_v2_graded"].values >= 0.5).mean())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), facecolor=SURFACE)
    for ax, (title, y, p) in zip(axes, [("Dev, 41 studies (temperature fitted here)", yd, pd_),
                                         ("Holdout, 17 studies", yh, ph)]):
        style(ax)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, label="Perfect calibration")
        for name, q, color, marker in [("Before scaling", p, ORANGE, "s"), ("After temperature scaling", cal(p), BLUE, "o")]:
            edges = np.linspace(0, 1, 11)
            idx = np.clip(np.digitize(q, edges) - 1, 0, 9)
            xs = [q[idx == k].mean() for k in range(10) if (idx == k).sum() >= 3]
            ys = [y[idx == k].mean() for k in range(10) if (idx == k).sum() >= 3]
            ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=f"{name} (ECE {ece(y, q):.3f})")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability", color=INK2)
        ax.set_ylabel("Observed fraction positive", color=INK2)
        ax.set_title(title, color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("Reliability of the fine-tuned RadImageNet model (all 12 findings pooled; bins with ≥3 predictions)",
                 color=INK, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(R / "eval_reliability.png", dpi=200, facecolor=SURFACE)


# ----------------------------------------------------------------------------- attention + grad-cam helpers
def forward_with_maps(bb, head, x_uint8, plane, seq):
    """One study: returns logits (L,), attention (K, L) and layer4 maps (K, 2048, 7, 7) with grad enabled."""
    x = x_uint8.cuda().float().div(255)
    x = F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)
    x = (x - bb.mean) / bb.std
    maps = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            maps.append(bb.tail(bb.trunk(x[i:i + 128])))
    h4 = torch.cat(maps).requires_grad_(True)
    f = F.adaptive_avg_pool2d(h4, 1).flatten(1)
    mask = torch.ones(1, len(f), dtype=torch.bool, device="cuda")
    logits, att = head(f[None], plane[None].cuda(), seq[None].cuda(), mask, return_att=True)
    return logits[0], att[0], h4, x


def attention(n_per_fold):
    tr, t, labels, sp, gold = setup()
    index = pd.read_parquet(FEAT_DIR / "index.parquet")
    rng = np.random.default_rng(0)
    plane_mass = {c: np.zeros(3) for c in labels}
    seq_mass = {c: np.zeros(3) for c in labels}
    central = {c: 0.0 for c in labels}
    base_plane, base_seq, base_central, n = np.zeros(3), np.zeros(3), 0.0, 0
    for k in range(N_FOLDS):
        bb, head = load_fold_model(k, labels)
        ids = np.flatnonzero(~sp.holdout.values & (sp.fold.values == k))
        ids = np.unique(np.concatenate([ids[gold[ids]], rng.choice(ids, n_per_fold, replace=False)]))
        ds = ft.StudyWindows(index, t.index[ids], None)
        for i in range(len(ds)):
            w, plane, seq, _ = ds[i]
            rows = ds.groups[ds.ids[i]]
            pos = rows[:, 1].astype(float) / np.maximum(rows[:, 2].astype(float) - 1, 1)
            is_central = (np.abs(pos - 0.5) <= 1 / 6).astype(float)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, att, _, _ = forward_with_maps(bb, head, w, plane, seq)
            att = att.float().cpu().numpy()
            pl, sq = plane.numpy(), seq.numpy()
            for j, c in enumerate(labels):
                plane_mass[c] += np.bincount(pl, att[:, j], 3)
                seq_mass[c] += np.bincount(sq, att[:, j], 3)
                central[c] += (att[:, j] * is_central).sum()
            base_plane += np.bincount(pl, minlength=3) / len(pl)
            base_seq += np.bincount(sq, minlength=3) / len(sq)
            base_central += is_central.mean()
            n += 1
        log.info("attention: fold %d done (%d studies so far)", k, n)
        del bb, head
        torch.cuda.empty_cache()
    base_plane, base_seq, base_central = base_plane / n, base_seq / n, base_central / n
    rows = []
    for c in labels:
        pm, sm = plane_mass[c] / n, seq_mass[c] / n
        rows.append({"finding": c, **{f"att_{p}": v for p, v in zip(PLANES, pm)},
                     **{f"att_{s}": v for s, v in zip(SEQS, sm)}, "att_central_third": central[c] / n,
                     **{f"enrich_{p}": v / b for p, v, b in zip(PLANES, pm, base_plane)}})
    res = pd.DataFrame(rows)
    res.loc[len(res)] = {"finding": "share of windows (baseline)", **{f"att_{p}": v for p, v in zip(PLANES, base_plane)},
                         **{f"att_{s}": v for s, v in zip(SEQS, base_seq)}, "att_central_third": base_central}
    res.to_csv(R / "eval_attention.csv", index=False)
    log.info("attention mass by plane / sequence (n=%d studies):\n%s", n, res.round(3).to_string(index=False))

    plot_attention(res, base_plane)


def plot_attention(res=None, base_plane=None):
    """Enrichment heatmap: attention share / window share per plane (1 = no preference). Diverging blue-red."""
    if res is None:
        res = pd.read_csv(R / "eval_attention.csv")
        base_plane = res.iloc[-1][[f"att_{p}" for p in PLANES]].values.astype(float)
    res = res.iloc[:-1]
    m = np.log2(res[[f"enrich_{p}" for p in PLANES]].values.astype(float))
    div = LinearSegmentedColormap.from_list("div", ["#d03b3b", "#ec9a9a", "#f0efec", "#86b6ef", "#1c5cab"])
    fig, ax = plt.subplots(figsize=(6.4, 6.6), facecolor=SURFACE)
    ax.imshow(m, cmap=div, vmin=-1, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{2 ** m[i, j]:.2f}x", ha="center", va="center", fontsize=9.5,
                    color="#ffffff" if abs(m[i, j]) > 0.7 else INK)
    ax.set_xticks(range(3), [f"{p}\n({b:.0%} of windows)" for p, b in zip(PLANES, base_plane)], color=INK2)
    ax.set_yticks(range(len(res)), res.finding, color=INK2)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title("Which MRI plane each finding attends to\n(attention share ÷ window share: "
                 "blue = preferred, red = avoided)", color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(R / "eval_attention_planes.png", dpi=200, facecolor=SURFACE)


def gradcam(findings):
    tr, t, labels, sp, gold = setup()
    index = pd.read_parquet(FEAT_DIR / "index.parquet")
    hold = pd.read_csv(R / "mil_preds" / f"{RUN}_holdout.csv", index_col=0)
    bb, head = load_fold_model(0, labels)  # fold-0 model never saw any holdout study
    cmap = LinearSegmentedColormap.from_list("cam", [(1, 1, 1, 0), (0.92, 0.41, 0.20, 0.85)])
    fig, axes = plt.subplots(len(findings), 3, figsize=(9, 3.1 * len(findings)), facecolor=SURFACE)
    for r, c in enumerate(findings):
        j = labels.index(c)
        pos = [s for s in hold.index if t.loc[s, c] == 1]
        if not pos:
            continue
        sid = max(pos, key=lambda s: hold.loc[s, c])
        ds = ft.StudyWindows(index, [sid], None)
        w, plane, seq, _ = ds[0]
        rows = ds.groups[sid]
        logits, att, h4, x = forward_with_maps(bb, head, w, plane, seq)
        logits[j].backward()
        cam = F.relu((h4.grad.mean((2, 3), keepdim=True) * h4).sum(1)).detach()  # (K, 7, 7)
        top = torch.argsort(att[:, j], descending=True)[:3].cpu().numpy()
        for col, wi in enumerate(top):
            ax = axes[r, col]
            img = w[wi, 1].numpy()
            m = F.interpolate(cam[wi][None, None], size=img.shape, mode="bilinear", align_corners=False)[0, 0]
            m = (m / (m.max() + 1e-6)).cpu().numpy()
            ax.imshow(img, cmap="gray")
            ax.imshow(m, cmap=cmap, vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{PLANES[rows[wi, 3]]}, slice {rows[wi, 1]}/{rows[wi, 2]}, attention {att[wi, j]:.2f}",
                         fontsize=8.5, color=INK2)
            if col == 0:
                ax.set_ylabel(f"{c}\np={torch.sigmoid(logits[j]).item():.2f} (verified +)", color=INK, fontsize=10)
        bb.zero_grad(), head.zero_grad()
    fig.suptitle("Grad-CAM on the 3 most-attended windows per finding (holdout studies, fold-0 model)",
                 color=INK, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(R / "eval_gradcam.png", dpi=170, facecolor=SURFACE)
    log.info("grad-cam figure -> %s", R / "eval_gradcam.png")


def profile():
    tr, t, labels, sp, gold = setup()
    index = pd.read_parquet(FEAT_DIR / "index.parquet")
    bb, head = load_fold_model(0, labels)
    ids = list(t.index[~sp.holdout.values][:40])
    ds = ft.StudyWindows(index, ids, None)
    n_params = lambda m: sum(p.numel() for p in m.parameters())
    torch.cuda.reset_peak_memory_stats()
    times, nwin = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(len(ds)):
            w, plane, seq, _ = ds[i]
            torch.cuda.synchronize()
            t0 = time.time()
            forward_with_maps(bb, head, w, plane, seq)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
            nwin.append(len(w))
    times = np.array(times[3:])  # skip warm-up
    res = {
        "inference_s_per_study_mean": times.mean(), "inference_s_per_study_p95": np.percentile(times, 95),
        "windows_per_study_mean": float(np.mean(nwin)), "peak_gpu_mem_inference_GB": torch.cuda.max_memory_allocated() / 1e9,
        "params_backbone_M": n_params(bb) / 1e6, "params_trainable_finetune_M": (n_params(bb.tail) + n_params(head)) / 1e6,
        "params_head_M": n_params(head) / 1e6,
        "model_size_MB_fp32": (n_params(bb) + n_params(head)) * 4 / 1e6,
        "finetune_train_min_per_fold (log)": 9.0, "frozen_head_train_min_per_fold (log)": 0.3,
        "feature_extraction_win_per_s (log)": 2450, "dicom_to_cache_cpu_s_per_study (log)": 32.5 * 60 * 8 / 4410,
        "llm_labels_v2_s_per_report (log, 4-bit 7B, RTX 3080 Ti)": 3 * 3600 / 4391,
        "gpu": torch.cuda.get_device_name(0),
    }
    pd.Series(res).to_csv(R / "eval_profile.csv", header=["value"])
    log.info("profile:\n%s", pd.Series(res).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["calibration", "attention", "gradcam"])
    ap.add_argument("--n_per_fold", type=int, default=120)
    ap.add_argument("--findings", nargs="+", default=["ACL", "Medial Meniscus", "Effusion", "Contusion"])
    args = ap.parse_args()
    for p in args.parts:
        if p == "attention_plot":
            plot_attention()
        elif p == "attention":
            attention(args.n_per_fold)
        elif p == "gradcam":
            gradcam(args.findings)
        else:
            globals()[p]()


if __name__ == "__main__":
    main()
