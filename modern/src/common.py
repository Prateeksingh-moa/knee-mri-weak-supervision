"""Shared paths, label helpers and logging for the modern track."""
import logging
import os
import sys
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ.get(
    "KNEE_DATA",
    "/ssd_scratch/prateek.singh/kaggle_cache/competitions/rsna-knee-abnormality-detection"))
WORK = Path(os.environ.get("KNEE_WORK", "/ssd_scratch/prateek.singh/knee_work"))   # big node-local outputs
OUT = Path(os.environ.get("KNEE_OUT", "/home2/prateek.singh/SMAI/modern/outputs"))  # small, backed-up outputs

CACHE_DIR = WORK / "cache"            # <study>/<series>.npy, uint8 (D, H, W)
SERIES_META = OUT / "series_meta.csv"  # one row per cached series
SPLITS = OUT / "splits.csv"
LLM_DIR = OUT / "llm_labels"

ID_COLS = {"StudyInstanceUID", "SeriesInstanceUID", "PatientID"}


def get_logger(name):
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    return logging.getLogger(name)


def read_train():
    return pd.read_csv(DATA_ROOT / "train.csv")


def text_col(df):
    """Name of the free-text report column (longest average string length)."""
    obj = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in ID_COLS]
    return max(obj, key=lambda c: df[c].astype(str).str.len().mean())


def label_cols(df):
    """The 12 binary target columns: numeric, non-ID, values within {0, 1, NaN}."""
    cols = []
    for c in df.columns:
        if c in ID_COLS or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if set(df[c].dropna().unique()) <= {0, 1}:
            cols.append(c)
    return cols


def gold_mask(df):
    """Rows with verified labels (all targets non-missing)."""
    return df[label_cols(df)].notna().all(axis=1)
