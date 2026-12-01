"""Step 1: convert every train/test DICOM series into a cached uint8 .npy volume.

Resumable: series whose .npy already exists are skipped (their meta is re-read from the
per-series json). Failures are logged to outputs/cache_failures.csv.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.common import CACHE_DIR, DATA_ROOT, OUT, SERIES_META, get_logger
from src.dicom import load_series

log = get_logger("cache")


def work(split, study, series):
    out_dir = CACHE_DIR / study
    npy, js = out_dir / f"{series}.npy", out_dir / f"{series}.json"
    if npy.exists() and js.exists():
        return json.loads(js.read_text()), None
    try:
        vol, meta = load_series(DATA_ROOT / f"{split}_series" / study / series)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(npy, vol)
    meta.update(split=split, StudyInstanceUID=study, SeriesInstanceUID=series)
    js.write_text(json.dumps(meta))
    return meta, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only first N studies per split (debug)")
    args = ap.parse_args()

    jobs = []
    for split in ["train", "test"]:
        csv = DATA_ROOT / f"{split}_series.csv"
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        if args.limit:
            df = df[df.StudyInstanceUID.isin(df.StudyInstanceUID.unique()[:args.limit])]
        jobs += [(split, r.StudyInstanceUID, r.SeriesInstanceUID) for r in df.itertuples()]
    log.info("%d series to process with %d workers", len(jobs), args.workers)

    metas, fails = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(work, *j): j for j in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            meta, err = fut.result()
            if err:
                fails.append((*futs[fut], err))
            else:
                metas.append(meta)
            if i % 500 == 0:
                log.info("%d/%d done, %d failed", i, len(jobs), len(fails))

    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame(metas)
    for split in ["train", "test"]:  # attach the official series descriptors
        csv = DATA_ROOT / f"{split}_series.csv"
        if csv.exists():
            ser = pd.read_csv(csv)
            meta = meta.merge(ser, on=["StudyInstanceUID", "SeriesInstanceUID"], how="left",
                              suffixes=("", f"_{split}"))
    for c in ["Fluid_Sensitive", "Fat_Suppression", "Anatomical_Plane"]:
        if f"{c}_test" in meta:
            meta[c] = meta[c].fillna(meta.pop(f"{c}_test"))
    meta.to_csv(SERIES_META, index=False)
    pd.DataFrame(fails, columns=["split", "StudyInstanceUID", "SeriesInstanceUID", "error"]).to_csv(
        OUT / "cache_failures.csv", index=False)
    log.info("cached %d series, %d failures -> %s", len(meta), len(fails), SERIES_META)
    if len(meta) and "Anatomical_Plane" in meta:
        agree = (meta.Anatomical_Plane.str.lower() == meta.plane_dicom).mean()
        log.info("plane from DICOM geometry agrees with CSV for %.1f%% of series", 100 * agree)


if __name__ == "__main__":
    main()
