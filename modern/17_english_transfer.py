"""Step 17 (ablation): can an English-only classical labeller label reports in other languages?

English-only system: NegEx states of the ENGLISH reports (confident present/absent) -> TF-IDF (char 2-5 + word 1-2,
vocabulary fitted on English reports only) + logistic regression per finding (same settings as step 9).
It is then applied, zero-shot, to every non-English report (English NegEx rules cannot read those, so the
classifier probability is the label).

Compared on the same non-English reports with:
  multilingual_combined : step-9 labels (9-language NegEx + cross-fitted multilingual TF-IDF)  <- current system
  multilingual_tfidf    : step-9 TF-IDF probability alone (cross-fitted, trained on all languages)
and, as an in-language upper bound, the English system scored on English reports (5-fold cross-fitted).

References: verified labels (few studies per language -> pooled over all non-English) and LLM v2 graded labels
(>= 0.5 -> positive; every report, per language). Writes outputs/results/english_transfer*.csv.
"""
import importlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.common import OUT, get_logger, gold_mask, label_cols, read_train, text_col
from src.lang import detect
from src.negex import normalise

log = get_logger("en_transfer")
step9 = importlib.import_module("09_negex_labels")


def fit_predict(X_tr, s_tr, X_te, labels):
    out = np.zeros((X_te.shape[0], len(labels)), np.float32)
    for j, c in enumerate(labels):
        conf = s_tr[c].isin(["present", "absent"]).values
        y = (s_tr[c] == "present").values.astype(int)
        if y[conf].sum() < 5 or (1 - y[conf]).sum() < 5:
            out[:, j] = y[conf].mean() if conf.any() else 0.0
            continue
        clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(X_tr[conf], y[conf])
        out[:, j] = clf.predict_proba(X_te)[:, 1]
    return out


def macro_auc(y, p):
    a = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return (float(np.mean(a)) if a else np.nan), len(a)


def main():
    tr = read_train()
    labels, col = label_cols(tr), text_col(tr)
    ids = tr.StudyInstanceUID.values
    lang = tr[col].map(detect).values
    en = lang == "en"
    texts = np.array([normalise(t) for t in tr[col]], dtype=object)
    rd = lambda p: pd.read_csv(p).set_index("StudyInstanceUID").loc[ids]
    states = rd(OUT / "negex_labels" / "states.csv")[labels]
    combined = rd(OUT / "negex_labels" / "combined.csv")[labels].values
    tfidf_ml = rd(OUT / "negex_labels" / "tfidf.csv")[labels].values
    llm = (rd(OUT / "llm_labels_v2" / "graded.csv")[labels].values >= 0.5).astype(int)
    gold = gold_mask(tr).values
    y_gold = np.nan_to_num(tr[labels].values)

    # vocabulary + classifiers from English reports only
    vec_char, vec_word = None, None
    import scipy.sparse as sp
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=300_000, sublinear_tf=True)
    vec_word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b")
    X_en = sp.hstack([vec_char.fit_transform(texts[en]), vec_word.fit_transform(texts[en])]).tocsr()
    X_all = sp.hstack([vec_char.transform(texts), vec_word.transform(texts)]).tocsr()
    log.info("English reports %d, vocabulary %d features", en.sum(), X_en.shape[1])

    en_sys = np.full((len(ids), len(labels)), np.nan, np.float32)
    en_sys[~en] = fit_predict(X_en, states[en], X_all[~en], labels)
    # in-language upper bound: 5-fold within English
    en_idx = np.flatnonzero(en)
    fold = np.random.default_rng(0).integers(0, 5, len(en_idx))
    for k in range(5):
        trk, tek = en_idx[fold != k], en_idx[fold == k]
        en_sys[tek] = fit_predict(X_all[trk], states.iloc[trk], X_all[tek], labels)
    pd.DataFrame(en_sys, index=ids, columns=labels).to_csv(OUT / "results" / "english_transfer_preds.csv",
                                                          index_label="StudyInstanceUID")

    systems = {"english_only": en_sys, "multilingual_combined": combined, "multilingual_tfidf": tfidf_ml}
    rows = []
    for lg in sorted(set(lang)):
        m = lang == lg
        for name, p in systems.items():
            a, n = macro_auc(llm[m], p[m])
            rows.append({"language": lg, "n_reports": int(m.sum()), "system": name, "auc_vs_llm_v2": a, "n_findings": n})
    for subset, m in [("non_english_all", ~en)]:
        for name, p in systems.items():
            a, n = macro_auc(llm[m], p[m])
            g = m & gold
            ag, ng = macro_auc(y_gold[g], p[g])
            rows.append({"language": subset, "n_reports": int(m.sum()), "system": name, "auc_vs_llm_v2": a,
                         "n_findings": n, "n_verified": int(g.sum()), "auc_vs_verified": ag})
    g = en & gold
    for name in ("english_only", "multilingual_combined"):
        ag, _ = macro_auc(y_gold[g], systems[name][g])
        rows.append({"language": "en (verified)", "n_reports": int(en.sum()), "system": name,
                     "n_verified": int(g.sum()), "auc_vs_verified": ag})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results" / "english_transfer.csv", index=False)
    wide = res[res.language.isin(sorted(set(lang)))].pivot(index="language", columns="system", values="auc_vs_llm_v2")
    wide.insert(0, "n_reports", res.groupby("language").n_reports.first())
    log.info("macro AUC vs LLM v2 labels, by report language ('en' row for english_only = in-language CV):\n%s",
             wide.round(3).to_string())
    log.info("pooled / verified:\n%s", res[~res.language.isin(sorted(set(lang)))].round(3).to_string(index=False))
    # per finding on non-English reports
    pf = pd.DataFrame({name: [roc_auc_score(llm[~en, j], p[~en, j]) for j in range(len(labels))]
                       for name, p in systems.items()}, index=labels)
    pf.to_csv(OUT / "results" / "english_transfer_per_finding.csv")
    log.info("per finding, non-English reports, AUC vs LLM v2:\n%s", pf.round(3).to_string())


if __name__ == "__main__":
    main()
