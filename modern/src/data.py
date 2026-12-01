"""Study-level 2.5D dataset over the cached volumes.

Each study -> up to MAX_SERIES series -> WINDOWS_PER_SERIES windows of 3 adjacent slices
(the 3 slices become the 3 input channels of an ImageNet 2D backbone). A study item is
  x      float tensor (N, 3, crop, crop)    N = windows from all chosen series
  plane  long  (N,)  0 sagittal / 1 coronal / 2 axial
  seq    long  (N,)  0 non-fluid / 1 fluid / 2 fluid + fat-sat
  y      float (12,) target (gold label if verified, else soft report label)
  w      float (12,) per-label loss weight
Use `collate` to pad N across a batch (returns a `mask`).
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .common import CACHE_DIR, SERIES_META

PLANES = {"sagittal": 0, "coronal": 1, "axial": 2}
MAX_SERIES = 6
WINDOWS_PER_SERIES = 8
MEAN, STD = 0.45, 0.25  # roughly matches uint8/255 MRI intensities after percentile scaling


def series_table(study_ids):
    meta = pd.read_csv(SERIES_META)
    meta = meta[meta.StudyInstanceUID.isin(set(study_ids))].copy()
    plane = meta.get("Anatomical_Plane", pd.Series(index=meta.index, dtype=object)).str.lower()
    meta["plane_id"] = plane.fillna(meta.plane_dicom).map(PLANES).fillna(0).astype(int)
    fluid = meta.get("Fluid_Sensitive", 0).fillna(0).astype(int)
    fat = meta.get("Fat_Suppression", 0).fillna(0).astype(int)
    meta["seq_id"] = np.where(fluid == 1, 1 + fat, 0)
    return {sid: g for sid, g in meta.groupby("StudyInstanceUID")}


def pick_series(g, rng=None):
    """Prefer one fluid-sensitive and one other series per plane, then fill up to MAX_SERIES."""
    g = g.sort_values(["plane_id", "seq_id"], ascending=[True, False])
    if rng is not None:
        g = g.sample(frac=1, random_state=int(rng.integers(1 << 31))).sort_values(
            ["plane_id", "seq_id"], ascending=[True, False], kind="stable")
    first = g.groupby(["plane_id", g.seq_id > 0]).head(1)
    rest = g.drop(first.index)
    return pd.concat([first, rest]).head(MAX_SERIES)


class KneeStudies(Dataset):
    def __init__(self, labels_df, label_cols, train=True, crop=224, weights_df=None):
        """labels_df: StudyInstanceUID + label_cols (NaN allowed -> weight 0)."""
        self.df = labels_df.reset_index(drop=True)
        self.label_cols = label_cols
        self.train, self.crop = train, crop
        self.series = series_table(self.df.StudyInstanceUID)
        self.weights = weights_df.set_index("StudyInstanceUID") if weights_df is not None else None
        self.df = self.df[self.df.StudyInstanceUID.isin(self.series)].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def _windows(self, vol, rng):
        d = len(vol)
        pad = np.pad(vol, ((1, 1), (0, 0), (0, 0)), mode="edge")
        if self.train:
            centres = np.sort(rng.choice(d, WINDOWS_PER_SERIES, replace=d < WINDOWS_PER_SERIES))
        else:
            centres = np.linspace(0, d - 1, WINDOWS_PER_SERIES).round().astype(int)
        return np.stack([pad[c:c + 3] for c in centres])  # (W, 3, H, W)

    def _augment(self, x, rng):
        h = x.shape[-1]
        c = self.crop
        if self.train:
            oy, ox = rng.integers(0, h - c + 1, 2)
            x = x[..., oy:oy + c, ox:ox + c]
            x = x * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08)  # contrast / brightness
        else:
            o = (h - c) // 2
            x = x[..., o:o + c, o:o + c]
        return x

    def __getitem__(self, i):
        row = self.df.iloc[i]
        sid = row.StudyInstanceUID
        rng = np.random.default_rng() if self.train else None
        xs, planes, seqs = [], [], []
        for s in pick_series(self.series[sid], rng).itertuples():
            vol = np.load(CACHE_DIR / sid / f"{s.SeriesInstanceUID}.npy", mmap_mode="r")
            win = self._windows(np.asarray(vol), rng or np.random.default_rng(0)).astype(np.float32) / 255.0
            xs.append(win)
            planes += [s.plane_id] * len(win)
            seqs += [s.seq_id] * len(win)
        x = self._augment(np.concatenate(xs), rng)
        x = (x - MEAN) / STD

        y = row[self.label_cols].values.astype(np.float32)
        w = (~np.isnan(y)).astype(np.float32)
        if self.weights is not None and sid in self.weights.index:
            w = w * self.weights.loc[sid, self.label_cols].values.astype(np.float32)
        return {"x": torch.from_numpy(np.ascontiguousarray(x)).float(),
                "plane": torch.tensor(planes), "seq": torch.tensor(seqs),
                "y": torch.from_numpy(np.nan_to_num(y)), "w": torch.from_numpy(w), "sid": sid}


def collate(items):
    n = max(it["x"].shape[0] for it in items)
    b = len(items)
    c, h, w = items[0]["x"].shape[1:]
    x = torch.zeros(b, n, c, h, w)
    plane = torch.zeros(b, n, dtype=torch.long)
    seq = torch.zeros(b, n, dtype=torch.long)
    mask = torch.zeros(b, n, dtype=torch.bool)
    for i, it in enumerate(items):
        k = it["x"].shape[0]
        x[i, :k], plane[i, :k], seq[i, :k], mask[i, :k] = it["x"], it["plane"], it["seq"], True
    return {"x": x, "plane": plane, "seq": seq, "mask": mask,
            "y": torch.stack([it["y"] for it in items]), "w": torch.stack([it["w"] for it in items]),
            "sid": [it["sid"] for it in items]}
