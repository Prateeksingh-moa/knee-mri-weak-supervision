"""Step 4: smoke-test the dataset/loader and save montages to eyeball orientation.

Writes outputs/montages/<study>.png: one row per cached series (middle 6 slices, canonical view)
and prints batch shapes + loader throughput.
"""
import time

import cv2
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.common import CACHE_DIR, OUT, SERIES_META, SPLITS, get_logger, label_cols, read_train
from src.data import KneeStudies, collate

log = get_logger("check")


def montage(sid, meta):
    rows = []
    for s in meta[meta.StudyInstanceUID == sid].itertuples():
        vol = np.load(CACHE_DIR / sid / f"{s.SeriesInstanceUID}.npy")
        idx = np.linspace(len(vol) * 0.25, len(vol) * 0.75, 6).astype(int)
        row = np.concatenate([cv2.resize(vol[i], (160, 160)) for i in idx], 1)
        tag = f"{getattr(s, 'Anatomical_Plane', '?')} dcm={s.plane_dicom} fluid={getattr(s, 'Fluid_Sensitive', '?')}"
        cv2.putText(row, tag, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1)
        rows.append(row)
    return np.concatenate(rows, 0)


def main():
    meta = pd.read_csv(SERIES_META)
    (OUT / "montages").mkdir(parents=True, exist_ok=True)
    sids = meta[meta.split == "train"].StudyInstanceUID.drop_duplicates()
    for sid in sids.sample(min(8, len(sids)), random_state=0):
        cv2.imwrite(str(OUT / "montages" / f"{sid[-12:]}.png"), montage(sid, meta))
    log.info("montages in %s", OUT / "montages")

    tr = read_train()
    labels = label_cols(tr)
    splits = pd.read_csv(SPLITS)
    df = tr.merge(splits, on="StudyInstanceUID")
    ds = KneeStudies(df[df.fold != 0][["StudyInstanceUID"] + labels], labels, train=True)
    dl = DataLoader(ds, batch_size=4, num_workers=6, collate_fn=collate, shuffle=True)
    t = time.time()
    for i, b in enumerate(dl):
        if i == 0:
            log.info("x %s mask %s y %s w %s planes %s", tuple(b["x"].shape), tuple(b["mask"].shape),
                     tuple(b["y"].shape), b["w"].sum().item(), b["plane"][0].tolist())
        if i == 20:
            break
    log.info("dataset size %d, %.2f s/batch (bs=4)", len(ds), (time.time() - t) / 21)


if __name__ == "__main__":
    main()
