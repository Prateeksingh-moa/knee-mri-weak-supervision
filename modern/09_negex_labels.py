"""Step 9: classical report labeller (research question 1 baseline): multilingual NegEx rules + TF-IDF/LR.

1. NegEx (src/negex.py) -> evidence state per finding (present / uncertain / absent / not_mentioned)
2. TF-IDF (char 2-5 + word 1-2 grams) + L2 logistic regression per finding, trained on the reports where NegEx
   is confident (present=1 / absent=0). Cross-fitted over the 5 folds: every report's probability comes from a
   model trained on the other folds; holdout studies are scored by a model trained on all non-holdout folds.
   No verified labels are used for training.
3. combined = NegEx state if the finding is mentioned (present 1 / uncertain 0.5 / absent 0), else TF-IDF prob.

Outputs (outputs/negex_labels/): states.csv, soft_labels.csv (NegEx, v1-style mapping), tfidf.csv,
combined.csv, coverage_by_language.csv, gold_eval.csv (AUC vs verified labels; dev41 and all58).
"""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.common import LLM_DIR, OUT, SPLITS, get_logger, gold_mask, label_cols, read_train, text_col
from src.lang import detect
from src.negex import label_report, normalise

log = get_logger("negex")
OUT_DIR = OUT / "negex_labels"
BINARY = {"present": 1.0, "uncertain": 0.5, "absent": 0.0, "not_mentioned": 0.0}


def tfidf_features(texts):
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True)
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b")
    return hstack([char.fit_transform(texts), word.fit_transform(texts)]).tocsr()


def cross_fit(X, states, folds, holdout, labels):
    """Out-of-fold TF-IDF probabilities trained on confident NegEx states."""
    prob = pd.DataFrame(np.nan, index=states.index, columns=labels)
    groups = [(folds == k, ~holdout & (folds != k)) for k in range(5)] + [(holdout, ~holdout)]
    for c in labels:
        conf = states[c].isin(["present", "absent"]).values
        y = (states[c] == "present").values.astype(int)
        for te, tr in groups:
            m = tr & conf
            if y[m].sum() < 5 or (1 - y[m]).sum() < 5:
                prob.loc[te, c] = y[m].mean() if m.any() else 0.0
                continue
            clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
            clf.fit(X[m], y[m])
            prob.loc[te, c] = clf.predict_proba(X[te])[:, 1]
    return prob


def _auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr = read_train()
    labels, report_col = label_cols(tr), text_col(tr)
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[tr.StudyInstanceUID]
    ids = tr.StudyInstanceUID.values

    # 1. rules
    states = pd.DataFrame([label_report(t, labels) for t in tr[report_col]], index=ids)
    states.to_csv(OUT_DIR / "states.csv", index_label="StudyInstanceUID")
    soft = states.replace(BINARY).astype(float)
    soft.to_csv(OUT_DIR / "soft_labels.csv", index_label="StudyInstanceUID")

    lang = tr[report_col].map(detect).values
    cov = (states != "not_mentioned").groupby(lang).mean().round(2)
    cov.insert(0, "n_reports", pd.Series(lang).value_counts())
    cov.to_csv(OUT_DIR / "coverage_by_language.csv")
    log.info("fraction of reports where each finding is mentioned, by language:\n%s", cov.to_string())

    # 2. TF-IDF cross-fitted on confident NegEx states
    X = tfidf_features([normalise(t) for t in tr[report_col]])
    log.info("tf-idf matrix %s", X.shape)
    tfidf = cross_fit(X, states, sp.fold.values, sp.holdout.values, labels)
    tfidf.to_csv(OUT_DIR / "tfidf.csv", index_label="StudyInstanceUID")

    # 3. combined
    combined = soft.where(states != "not_mentioned", tfidf)
    combined.to_csv(OUT_DIR / "combined.csv", index_label="StudyInstanceUID")

    # 4. evaluation vs verified labels (decide on dev41; all58 includes the holdout)
    llm = pd.read_csv(LLM_DIR / "soft_labels.csv").set_index("StudyInstanceUID")
    g = tr[gold_mask(tr)].set_index("StudyInstanceUID")
    hold = sp.holdout
    rows = []
    for subset, idx in [("dev41", g.index[~hold.loc[g.index].values]), ("all58", g.index)]:
        for c in labels:
            y = g.loc[idx, c].values
            rows.append({"subset": subset, "label": c, "pos": int(y.sum()),
                         "negex": _auc(y, soft.loc[idx, c].values), "tfidf": _auc(y, tfidf.loc[idx, c].values),
                         "negex+tfidf": _auc(y, combined.loc[idx, c].values),
                         "llm_v1": _auc(y, llm.loc[idx, c].values),
                         "negex_mentioned": float((states.loc[idx, c] != "not_mentioned").mean())})
    res = pd.DataFrame(rows)
    macro = res.groupby("subset")[["negex", "tfidf", "negex+tfidf", "llm_v1", "negex_mentioned"]].mean().reset_index()
    macro["label"], macro["pos"] = "MACRO", np.nan
    res = pd.concat([res, macro[res.columns]], ignore_index=True)
    res.to_csv(OUT_DIR / "gold_eval.csv", index=False)
    log.info("AUC vs verified labels:\n%s", res.round(3).to_string(index=False))

    # agreement with the LLM on all reports (sanity check)
    llm_states = (llm[labels] >= 0.5)
    agree = ((soft[labels] >= 0.5) == llm_states.loc[soft.index]).mean().round(3)
    log.info("NegEx vs LLM v1 agreement (present-or-uncertain vs not), all 4407 reports:\n%s", agree.to_string())


if __name__ == "__main__":
    main()
