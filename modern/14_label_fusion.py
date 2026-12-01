"""Step 14: reliability-weighted fusion of the report labellers (Dawid-Skene EM, per finding and per language).

Every labeller is treated as a noisy annotator with its own confusion matrix P(output | true label). The true
label of each (study, finding) is latent; EM alternates between the posterior P(true = 1) and the confusion
matrices + prior. Novel part: reliability AND prevalence are estimated per finding x report language, shrunk
towards the finding-level pooled estimate (Dirichlet prior of strength --shrink), so e.g. NegEx can be trusted
for Spanish ACL but not for Turkish ACL. No verified labels are used (fully unsupervised) -> evaluation on all
58 verified studies stays clean; variants are fixed in advance, not chosen on the verified labels.

Labellers (categorical outputs):
  llm_v1, llm_v2, negex   4 states: absent / not_mentioned / uncertain / present
  tfidf                   TF-IDF probability, 4 per-finding quantile bins (trained on NegEx -> correlated with it)
Variants: ds_pooled (no language), ds_lang (per-language), ds_lang_no_tfidf, ds_lang_no_v1 (drops the
labeller most correlated with another one, since Dawid-Skene assumes conditionally independent errors).
Outputs in outputs/label_fusion/: posterior_<variant>.csv, reliability.csv, gold_eval.csv
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.common import LLM_DIR, OUT, SPLITS, get_logger, gold_mask, label_cols, read_train, text_col
from src.lang import detect

log = get_logger("fusion")
DIR = OUT / "label_fusion"
STATES = ["absent", "not_mentioned", "uncertain", "present"]
VOTE = {"absent": 0.0, "not_mentioned": 0.0, "uncertain": 0.5, "present": 1.0}
VARIANTS = {
    "ds_pooled": dict(lang=False, labellers=["llm_v1", "llm_v2", "negex", "tfidf"]),
    "ds_lang": dict(lang=True, labellers=["llm_v1", "llm_v2", "negex", "tfidf"]),
    "ds_lang_no_tfidf": dict(lang=True, labellers=["llm_v1", "llm_v2", "negex"]),
    "ds_lang_no_v1": dict(lang=True, labellers=["llm_v2", "negex", "tfidf"]),
}


def load_labellers(ids, labels):
    """Dict labeller -> (N, L) int array of categories (-1 = missing) and number of categories."""
    v1 = {}
    for line in open(LLM_DIR / "raw.jsonl"):
        r = json.loads(line)
        if r.get("ok"):
            v1[r["StudyInstanceUID"]] = r["states"]
    code = {s: i for i, s in enumerate(STATES)}
    out = {"llm_v1": np.array([[code.get(v1[s].get(c, "not_mentioned"), 1) if s in v1 else -1 for c in labels]
                               for s in ids])}
    v2 = pd.read_csv(OUT / "llm_labels_v2" / "states.csv").set_index("StudyInstanceUID").loc[ids]
    out["llm_v2"] = np.stack([v2[f"{c}__state"].map(code).fillna(-1).astype(int).values for c in labels], 1)
    ng = pd.read_csv(OUT / "negex_labels" / "states.csv").set_index("StudyInstanceUID").loc[ids]
    out["negex"] = np.stack([ng[c].map(code).fillna(-1).astype(int).values for c in labels], 1)
    tf = pd.read_csv(OUT / "negex_labels" / "tfidf.csv").set_index("StudyInstanceUID").loc[ids][labels]
    out["tfidf"] = np.stack([pd.qcut(tf[c].rank(method="first"), 4, labels=False).values for c in labels], 1)
    return out, {"llm_v1": 4, "llm_v2": 4, "negex": 4, "tfidf": 4}


def init_posterior(obs, names):
    """Mean vote of the state labellers (+ top TF-IDF bin), used to start EM so that z=1 means 'present'."""
    votes = []
    for m in names:
        x = obs[m]
        v = np.where(x < 0, np.nan, np.take(np.array([VOTE[s] for s in STATES]), x.clip(0)) if m != "tfidf"
                     else (x == 3).astype(float))
        votes.append(v)
    q = np.nanmean(np.stack(votes), 0)
    return np.clip(np.nan_to_num(q, nan=0.1), 0.02, 0.98)


def dawid_skene(x, K, groups, q0, n_groups, shrink=20.0, alpha=0.5, iters=50):
    """One finding. x: (N, M) categories (-1 missing); groups: (N,) language ids. Returns posterior, theta."""
    N, M = x.shape
    q = q0.copy()
    for _ in range(iters):
        Z = np.stack([1 - q, q], 1)                                            # (N, 2)
        theta = np.zeros((n_groups, M, 2, K))
        for m in range(M):
            ok = x[:, m] >= 0
            onehot = np.eye(K)[x[ok, m]]                                       # (n, K)
            cnt = np.zeros((n_groups, 2, K))
            np.add.at(cnt, groups[ok], Z[ok][:, :, None] * onehot[:, None, :])
            pooled = cnt.sum(0) + alpha
            pooled /= pooled.sum(-1, keepdims=True)
            t = cnt + shrink * pooled + alpha / K
            theta[:, m] = t / t.sum(-1, keepdims=True)
        cnt_pi = np.zeros((n_groups, 2))
        np.add.at(cnt_pi, groups, Z)
        pi_pool = (cnt_pi.sum(0) + 1) / (N + 2)
        pi = (cnt_pi + shrink * pi_pool) / (cnt_pi.sum(1, keepdims=True) + shrink)
        logp = np.log(pi[groups])                                              # (N, 2)
        for m in range(M):
            ok = x[:, m] >= 0
            logp[ok] += np.log(theta[groups[ok], m, :, x[ok, m]])
        q_new = 1 / (1 + np.exp(logp[:, 0] - logp[:, 1]))
        if np.abs(q_new - q).max() < 1e-5:
            q = q_new
            break
        q = q_new
    return q, theta, pi


def macro_auc(y, p):
    a = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    return float(np.mean(a))


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    tr = read_train()
    labels = label_cols(tr)
    ids = tr.StudyInstanceUID.values
    lang = tr[text_col(tr)].map(detect).values
    langs = sorted(set(lang))
    sp = pd.read_csv(SPLITS).set_index("StudyInstanceUID").loc[ids]
    gold = gold_mask(tr).values
    y = np.nan_to_num(tr[labels].values).astype(float)
    obs, K = load_labellers(ids, labels)
    masks = {"dev41": gold & ~sp.holdout.values, "holdout17": gold & sp.holdout.values, "all58": gold}

    refs = {"llm_v2_graded": pd.read_csv(OUT / "llm_labels_v2" / "graded.csv").set_index("StudyInstanceUID"),
            "negex_tfidf": pd.read_csv(OUT / "negex_labels" / "combined.csv").set_index("StudyInstanceUID")}
    refs = {k: v.loc[ids][labels].values for k, v in refs.items()}
    refs["ensemble"] = (refs["llm_v2_graded"] + refs["negex_tfidf"]) / 2
    rows = [{"source": k, **{n: macro_auc(y[m], p[m]) for n, m in masks.items()}} for k, p in refs.items()]

    rel = []
    for name, cfg in VARIANTS.items():
        names = cfg["labellers"]
        g = np.array([langs.index(l) for l in lang]) if cfg["lang"] else np.zeros(len(ids), int)
        ng = len(langs) if cfg["lang"] else 1
        q0 = init_posterior(obs, names)
        post = np.zeros((len(ids), len(labels)))
        for j, c in enumerate(labels):
            x = np.stack([obs[m][:, j] for m in names], 1)
            post[:, j], theta, pi = dawid_skene(x, 4, g, q0[:, j], ng)
            if name == "ds_lang":   # reliability table: P(present-type output | truth) per labeller x language
                for gi in range(ng):
                    for mi, m in enumerate(names):
                        hi = 3   # 'present' state, or top TF-IDF quartile
                        rel.append({"finding": c, "language": langs[gi], "labeller": m,
                                    "sensitivity": theta[gi, mi, 1, hi], "false_pos_rate": theta[gi, mi, 0, hi],
                                    "prevalence": pi[gi, 1], "n": int((g == gi).sum())})
        pd.DataFrame(post, index=pd.Index(ids, name="StudyInstanceUID"), columns=labels).to_csv(
            DIR / f"posterior_{name}.csv")
        rows.append({"source": name, **{n: macro_auc(y[m], post[m]) for n, m in masks.items()}})
        log.info("%-18s %s", name, {n: round(v, 3) for n, v in rows[-1].items() if n != "source"})
    pd.DataFrame(rel).to_csv(DIR / "reliability.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(DIR / "gold_eval.csv", index=False)
    log.info("\n%s", res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
