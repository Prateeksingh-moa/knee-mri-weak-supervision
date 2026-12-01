"""Step 5: frozen-backbone feature extraction for every 3-slice window of every cached series.

For each series with D cached slices we extract D windows (slices c-1, c, c+1 as RGB, edge-padded),
resized 256 -> 224 so the full 153.6 mm field of view is kept.

Outputs (FEAT_DIR = /ssd_scratch/prateek.singh/knee_features):
  index.parquet          one row per window: StudyInstanceUID, SeriesInstanceUID, split, slice_idx,
                         n_slices, plane_id, seq_id   (row i <-> feature row i of every model)
  <model>/feats.npy      float16 (n_windows, dim)
  <model>/DONE           written when a model finished
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.common import CACHE_DIR, SERIES_META, get_logger
from src.data import series_table

log = get_logger("extract")
FEAT_DIR = Path(os.environ.get("KNEE_FEATS", "/ssd_scratch/prateek.singh/knee_features"))
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
MODELS = ["radimagenet_r50", "imagenet_r50", "biomedclip_vitb16", "dinov2_vitb14"]


def build_model(name):
    """Return (model mapping normalised (B,3,224,224) -> (B,dim), (mean, std), dim)."""
    import torchvision
    if name == "radimagenet_r50":
        from huggingface_hub import hf_hub_download
        sd = torch.load(hf_hub_download("Lab-Rasool/RadImageNet", "ResNet50.pt"),
                        map_location="cpu", weights_only=True)
        # checkpoint is nn.Sequential(*list(resnet50.children())[:-2]): backbone.<i>.* -> torchvision names
        names = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}
        sd = {names[k.split(".")[1]] + k[len("backbone.") + len(k.split(".")[1]):]: v for k, v in sd.items()}
        m = torchvision.models.resnet50()
        missing, unexpected = m.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith("fc.")]
        if bad or unexpected:
            raise RuntimeError(f"RadImageNet weights do not match resnet50: missing={bad[:5]} unexpected={unexpected[:5]}")
        m.fc = torch.nn.Identity()
        return m, IMAGENET, 2048
    if name == "imagenet_r50":
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        m.fc = torch.nn.Identity()
        return m, IMAGENET, 2048
    if name == "biomedclip_vitb16":
        import open_clip
        clip, _ = open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        return clip.visual.trunk, CLIP, clip.visual.trunk.num_features  # pooled CLS, before CLIP projection
    if name == "dinov2_vitb14":
        from transformers import AutoModel
        dino = AutoModel.from_pretrained("facebook/dinov2-base")

        class Dino(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(pixel_values=x).pooler_output  # layer-normed CLS token

        return Dino(dino), IMAGENET, dino.config.hidden_size
    raise ValueError(name)


class SeriesWindows(Dataset):
    """Item = all windows of one series as uint8 (D, 3, 256, 256)."""

    def __init__(self, index):
        self.series = index.drop_duplicates("SeriesInstanceUID")[["StudyInstanceUID", "SeriesInstanceUID"]].values

    def __len__(self):
        return len(self.series)

    def __getitem__(self, i):
        study, series = self.series[i]
        vol = np.load(CACHE_DIR / study / f"{series}.npy")
        pad = np.pad(vol, ((1, 1), (0, 0), (0, 0)), mode="edge")
        win = np.stack([pad[c:c + 3] for c in range(len(vol))])
        return torch.from_numpy(win)


def build_index():
    path = FEAT_DIR / "index.parquet"
    if path.exists():
        return pd.read_parquet(path)
    meta = pd.read_csv(SERIES_META)
    tables = series_table(meta.StudyInstanceUID.unique())
    meta = pd.concat(tables.values())
    meta = meta.sort_values(["split", "StudyInstanceUID", "SeriesInstanceUID"])
    rows = [(r.StudyInstanceUID, r.SeriesInstanceUID, r.split, c, r.n_slices, r.plane_id, r.seq_id)
            for r in meta.itertuples() for c in range(int(r.n_slices))]
    index = pd.DataFrame(rows, columns=["StudyInstanceUID", "SeriesInstanceUID", "split", "slice_idx",
                                        "n_slices", "plane_id", "seq_id"])
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    index.to_parquet(path, index=False)
    return index


@torch.no_grad()
def extract(name, index, args):
    out_dir = FEAT_DIR / name
    if (out_dir / "DONE").exists():
        log.info("%s already done, skipping", name)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    # optional input-scaling override: "<model>@unit" -> [0, 1], "<model>@pm1" -> [-1, 1]
    base, _, scaling = name.partition("@")
    model, (mean, std), dim = build_model(base)
    if scaling:
        mean, std = {"unit": ((0, 0, 0), (1, 1, 1)), "pm1": ((0.5,) * 3, (0.5,) * 3)}[scaling]
    model = model.cuda().eval().half()
    mean = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(std, device="cuda").view(1, 3, 1, 1)

    feats = np.lib.format.open_memmap(out_dir / "feats.npy", mode="w+", dtype=np.float16,
                                      shape=(len(index), dim))
    dl = DataLoader(SeriesWindows(index), batch_size=args.series_per_batch, num_workers=args.workers,
                    collate_fn=lambda b: torch.cat(b), pin_memory=True)
    pos, t0 = 0, time.time()
    for i, win in enumerate(dl):
        x = win.cuda(non_blocking=True).float().div_(255)
        x = F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)
        x = ((x - mean) / std).half()
        for j in range(0, len(x), args.chunk):
            f = model(x[j:j + args.chunk]).float()
            feats[pos:pos + len(f)] = f.cpu().numpy().astype(np.float16)
            pos += len(f)
        if i % 200 == 0:
            log.info("%s %d/%d windows (%.0f win/s)", name, pos, len(index), pos / (time.time() - t0 + 1e-9))
    if pos != len(index):
        raise RuntimeError(f"{name}: wrote {pos} rows, expected {len(index)}")
    feats.flush()
    bad = ~np.isfinite(feats[:]).all(1)
    log.info("%s done: %d windows, dim %d, %.1f min, non-finite rows %d", name, pos, dim,
             (time.time() - t0) / 60, bad.sum())
    (out_dir / "DONE").write_text(f"{pos} {dim}\n")
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--series_per_batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=128, help="windows per forward pass")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    index = build_index()
    log.info("%d windows from %d series / %d studies -> %s", len(index), index.SeriesInstanceUID.nunique(),
             index.StudyInstanceUID.nunique(), FEAT_DIR)
    for name in args.models:
        extract(name, index, args)


if __name__ == "__main__":
    main()
