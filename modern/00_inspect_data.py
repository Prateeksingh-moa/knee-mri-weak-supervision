"""Step 0: sanity-check the extracted competition data and write a summary."""
import json

import pandas as pd

from src.common import DATA_ROOT, OUT, get_logger, gold_mask, label_cols, text_col

log = get_logger("inspect")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"files": sorted(p.name for p in DATA_ROOT.iterdir())}

    for name in ["train.csv", "train_series.csv", "test.csv", "test_series.csv", "sample_submission.csv"]:
        p = DATA_ROOT / name
        if not p.exists():
            log.warning("missing %s", name)
            continue
        df = pd.read_csv(p)
        summary[name] = {"shape": list(df.shape), "columns": list(df.columns),
                         "head": df.head(2).astype(str).to_dict("records")}
        log.info("%s %s %s", name, df.shape, list(df.columns))

    tr = pd.read_csv(DATA_ROOT / "train.csv")
    labels, report = label_cols(tr), text_col(tr)
    gold = gold_mask(tr)
    summary["label_cols"] = labels
    summary["report_col"] = report
    summary["n_studies"] = len(tr)
    summary["n_gold"] = int(gold.sum())
    summary["gold_prevalence"] = tr.loc[gold, labels].mean().round(3).to_dict()
    lens = tr[report].astype(str).str.len()
    summary["report_chars"] = lens.describe().round(1).to_dict()
    log.info("labels=%s report_col=%s gold=%d/%d", labels, report, gold.sum(), len(tr))

    ser = pd.read_csv(DATA_ROOT / "train_series.csv")
    summary["series_per_study"] = ser.groupby("StudyInstanceUID").size().describe().round(2).to_dict()
    for c in ["Anatomical_Plane", "Fluid_Sensitive", "Fat_Suppression"]:
        if c in ser:
            summary[f"series_{c}"] = ser[c].value_counts().to_dict()
    on_disk = {p.name for p in (DATA_ROOT / "train_series").iterdir()}
    summary["train_studies_on_disk"] = len(on_disk)
    summary["train_studies_missing_on_disk"] = len(set(tr.StudyInstanceUID) - on_disk)

    with open(OUT / "data_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    log.info("wrote %s", OUT / "data_summary.json")


if __name__ == "__main__":
    main()
