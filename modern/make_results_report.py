"""Collect every experiment result so far into outputs/results/RESULTS.txt (re-run after new experiments)."""
import json
from datetime import date

import pandas as pd

from src.common import OUT

R = OUT / "results"
NAMES = {"radimagenet_r50": "RadImageNet ResNet-50 (ImageNet norm - WRONG scaling)",
         "radimagenet_r50@unit": "RadImageNet ResNet-50 ([0,1] scaling)",
         "radimagenet_r50@pm1": "RadImageNet ResNet-50 ([-1,1] scaling)",
         "imagenet_r50": "ImageNet ResNet-50", "biomedclip_vitb16": "BiomedCLIP ViT-B/16",
         "dinov2_vitb14": "DINOv2 ViT-B/14"}


def section(title):
    return f"\n{'=' * 90}\n{title}\n{'=' * 90}\n"


FUSION_NOTE = (
    "\nFindings: (1) fusion beats every single labeller as a label (dev41 0.86-0.87 vs 0.834 LLM v2 graded)\n"
    "but not the plain average ensemble (0.876); per-language reliability does not clearly help (dev41 0.863\n"
    "vs 0.873 pooled; holdout 0.821 vs 0.804 - opposite directions, both within noise of 17-41 studies).\n"
    "(2) As classifier targets, ds_pooled is the best frozen-feature label source (CV 0.862 / holdout 0.858\n"
    "vs 0.857 / 0.853 for LLM v2 graded) - a small gain, inside the CIs. (3) The reliability tables are the\n"
    "useful output: NegEx sensitivity drops from 0.83 (en) to 0.53-0.62 (hr, tr, de, bg) -> the rule lexicon\n"
    "under-covers those languages; LLM v2 is the most sensitive labeller everywhere but has its highest false-\n"
    "positive rate on Croatian (0.13); TF-IDF is weak and very language-dependent. Caveat: Dawid-Skene assumes\n"
    "independent labeller errors; v1/v2 (same LLM) and NegEx/TF-IDF (TF-IDF trained on NegEx) are correlated.\n")


def main():
    s = []
    s.append(f"RSNA 2026 Knee Abnormality Detection - modern track results (generated {date.today()})\n")
    s.append("How to read the metrics:\n"
             "  gold_auc = macro AUC (mean over 12 findings) vs the VERIFIED labels. Out-of-fold over the 41\n"
             "             non-holdout verified studies (5 folds). This is the real target but very noisy\n"
             "             (roughly +/-0.05-0.07 for a single number).\n"
             "  llm_auc  = macro AUC vs the LLM report labels (>=0.5 -> positive), out-of-fold over ~4,390\n"
             "             studies. Large and stable, but only as good as the LLM labels.\n"
             "  The 17 holdout verified studies have NOT been used anywhere yet (kept for the final test).\n"
             "  Hyper-parameters (weight decay) are always selected by llm_auc, never by gold_auc.\n")

    # ---------------------------------------------------------------- data
    d = json.load(open(OUT / "data_summary.json"))
    s.append(section("1. DATA"))
    s.append(f"Training studies: {d['n_studies']}   verified (gold) studies: {d['n_gold']}\n"
             f"Series per study: mean {d['series_per_study']['mean']}, min {d['series_per_study']['min']:.0f}, "
             f"max {d['series_per_study']['max']:.0f}   (every study has sagittal, coronal and axial)\n"
             f"Train series: {d['train_series.csv']['shape'][0]}   test.csv studies (public sample only): "
             f"{d['test.csv']['shape'][0]}\n")
    s.append("Prevalence among the 58 verified studies:\n")
    s.append("".join(f"  {k:18s} {v:.3f}\n" for k, v in d["gold_prevalence"].items()))
    s.append("Split: 17 verified studies held out; remaining studies in 5 folds (~878 each, 8-9 verified per fold).\n")
    meta = pd.read_csv(OUT / "series_meta.csv")
    fails = pd.read_csv(OUT / "cache_failures.csv")
    s.append(f"Image cache: {len(meta)} series cached, {len(fails)} failures; volumes (<=32, 256, 256) uint8, "
             f"0.6 mm in-plane, canonical orientation.\n")

    # ---------------------------------------------------------------- LLM labels
    s.append(section("2. LLM REPORT LABELS (Qwen2.5-7B-Instruct, 4-bit) vs 58 verified studies"))
    s.append("States: present=1, uncertain=0.5, absent / not mentioned=0.  4401/4407 reports parsed.\n\n")
    g = pd.read_csv(OUT / "llm_labels" / "gold_eval.csv")
    s.append(g.round(3).to_string(index=False) + "\n")

    # ---------------------------------------------------------------- baseline probe
    s.append(section("3. FROZEN FEATURES, NO ALIGNMENT: linear probe on pooled study vectors (100% labels)"))
    s.append("mean  = average of all windows of the study; plane = concat of per-plane averages.\n\n")
    b = pd.concat([pd.read_csv(R / "probe_baseline_4models.csv"), pd.read_csv(R / "probe_baseline.csv")])
    b = b.drop_duplicates(["model", "pooling"], keep="last")
    b["backbone"] = b.model.map(NAMES)
    s.append(b[["backbone", "pooling", "wd", "gold_auc", "llm_auc"]].round(3).to_string(index=False) + "\n")
    s.append("\nFinding: RadImageNet needs [-1,1] input scaling (model card's ImageNet norm is wrong): "
             "llm_auc 0.70 -> 0.80.\nWith correct scaling it is the best backbone.\n")

    # ---------------------------------------------------------------- alignment
    s.append(section("4. IMAGE-REPORT CONTRASTIVE ALIGNMENT vs NO ALIGNMENT (100% labels)"))
    s.append("Alignment: frozen window features -> attention pooling + plane/sequence embeddings, aligned with\n"
             "frozen BiomedBERT embeddings of the LLM English summaries (symmetric InfoNCE, 40 epochs, batch 256).\n"
             "R@1 / R@10 = held-out image->report retrieval among ~878 studies (chance R@1 = 0.0011).\n\n")
    a = pd.read_csv(R / "summary_align_vs_baseline.csv")
    a["model"] = a.model.map(NAMES)
    s.append(a.to_string(index=False) + "\n")
    s.append("\nFinding: alignment learns a real image-report link (retrieval 40-55x chance) but adds ~nothing\n"
             "to the probe when all ~3,500 training studies are labelled.\n")

    # ---------------------------------------------------------------- label efficiency
    s.append(section("5. LABEL EFFICIENCY: probe trained on a fraction of labelled studies (3 random subsets)"))
    s.append("1% ~ 35, 2% ~ 70, 5% ~ 175, 10% ~ 350, 25% ~ 880, 100% ~ 3,500 labelled training studies per fold.\n"
             "Alignment always uses all training reports (unlabelled text); only the labelled set shrinks.\n\n")
    le = pd.read_csv(R / "label_efficiency_all.csv")
    for m in le.model.unique():
        x = le[le.model == m].groupby(["fraction", "input"])[["llm_auc", "gold_auc"]].mean().unstack("input")
        t = pd.DataFrame({"llm_baseline": x[("llm_auc", "baseline")], "llm_aligned": x[("llm_auc", "aligned")],
                          "llm_gain": x[("llm_auc", "aligned")] - x[("llm_auc", "baseline")],
                          "gold_baseline": x[("gold_auc", "baseline")], "gold_aligned": x[("gold_auc", "aligned")],
                          "gold_gain": x[("gold_auc", "aligned")] - x[("gold_auc", "baseline")]})
        s.append(f"{NAMES.get(m, m)}\n{t.round(3).to_string()}\n\n")
    s.append("Finding: with scarce labels alignment helps every backbone at every fraction (+0.02 to +0.04\n"
             "llm_auc); on verified labels aligned > baseline in 19 of 20 limited-label settings (one tie:\n"
             "DINOv2 at 25%). Aligned features with 10% labels ~ baseline with 25%.\n"
             "Gain vanishes at 100% labels. Figure: label_efficiency.png\n")

    # ---------------------------------------------------------------- report labellers (RQ1)
    neg_eval = OUT / "negex_labels" / "gold_eval.csv"
    if neg_eval.exists():
        s.append(section("6. REPORT LABELLERS (RQ1): NegEx / TF-IDF vs LLM, AUC vs verified labels"))
        s.append("NegEx: multilingual rules (9 languages) -> present / uncertain / absent / not_mentioned\n"
                 "       (present=1, uncertain=0.5, otherwise 0).\n"
                 "TF-IDF: char 2-5 + word 1-2 grams, logistic regression per finding trained on confident NegEx\n"
                 "        labels (cross-fitted over folds; no verified labels used).\n"
                 "NegEx+TF-IDF: NegEx state where the report mentions the finding, else the TF-IDF probability.\n"
                 "negex_mentioned: fraction of these studies where NegEx found the finding mentioned.\n"
                 "CAVEAT: the NegEx lexicon and LLM prompt v2 were written after reading the v1 error analysis on\n"
                 "these same 41 studies, so their dev41 scores are optimistic. Unbiased check = 17 holdout, at the end.\n\n")
        ne = pd.read_csv(neg_eval)
        v2_eval = OUT / "llm_labels_v2" / "gold_eval.csv"
        if v2_eval.exists():
            v2 = pd.read_csv(v2_eval)[["subset", "label", "v2_binary", "v2_graded"]]
            ne = ne.merge(v2, on=["subset", "label"], how="left")
        else:
            s.append("(LLM v2 not finished yet - its columns will appear when outputs/llm_labels_v2/gold_eval.csv exists)\n\n")
        cols = [c for c in ["label", "pos", "negex", "tfidf", "negex+tfidf", "llm_v1", "v2_binary", "v2_graded",
                            "negex_mentioned"] if c in ne]
        s.append("dev41 (41 non-holdout verified studies):\n")
        s.append(ne[ne.subset == "dev41"][cols].round(3).to_string(index=False) + "\n\n")
        s.append("Macro AUC, dev41 vs all58 (all58 includes the 17 holdout studies):\n")
        s.append(ne[ne.label == "MACRO"][["subset"] + cols[2:-1]].round(3).to_string(index=False) + "\n\n")
        cov = pd.read_csv(OUT / "negex_labels" / "coverage_by_language.csv").rename(columns={"Unnamed: 0": "lang"})
        s.append("NegEx coverage: fraction of reports where each finding is mentioned, by language:\n")
        s.append(cov.to_string(index=False) + "\n")
        s.append("\nFinding: NegEx alone 0.785 < LLM v1 0.812, but NegEx+TF-IDF 0.827 ~ LLM v1 (difference within the\n"
                 "noise of 41 studies). Rules are better on ACL / menisci / synovitis, the LLM on lateral OA,\n"
                 "contusion and fracture. Rules recognise a mention only ~57% of the time (OA and synovitis ~30%);\n"
                 "TF-IDF fills those gaps. LLM v2 (prompt fixed after the v1 error analysis): binary 0.805, graded\n"
                 "(severity + not-mentioned vs absent) 0.834; medial meniscus 0.75 -> 0.91 (degeneration no longer\n"
                 "counted as tear).\n")

    # ---------------------------------------------------------------- label sources as image-model targets
    ls = R / "label_sources.csv"
    if ls.exists():
        s.append(section("7. WHICH LABELS TRAIN THE BEST IMAGE MODEL? (RQ1, downstream)"))
        s.append("Same frozen RadImageNet [-1,1] mean-pooled features and 5-fold linear probe as section 3; only the\n"
                 "training target changes (verified label where available). soft = the source's score as BCE target,\n"
                 "hard = score >= 0.5. ensemble = mean(LLM v2 graded, NegEx+TF-IDF). Both columns: macro AUC vs the\n"
                 "41 non-holdout verified studies (labels directly / image-model out-of-fold predictions).\n"
                 "Weight decay chosen by agreement with each source's own labels, never by verified labels.\n\n")
        s.append(pd.read_csv(ls).round(3).to_string(index=False) + "\n")
        s.append("\nFinding: better report labels (ensemble 0.876 vs v1 0.812) do NOT give a better image model\n"
                 "(0.81-0.83 for every LLM-based source; differences within the noise of 41 studies). With frozen\n"
                 "features + a linear probe the image representation, not label quality, is the bottleneck.\n"
                 "NegEx+TF-IDF labels train a worse image model (0.77 / 0.74) despite similar direct label AUC.\n")

    # ---------------------------------------------------------------- attention-MIL classifier
    ac = R / "attention_classifier.csv"
    if ac.exists():
        s.append(section("8. TRAINED ATTENTION CLASSIFIER (frozen RadImageNet [-1,1] window features)"))
        s.append("Per-finding gated attention over all windows of a study (+ plane / sequence embeddings) -> 12 heads.\n"
                 "Targets: soft labels (ensemble = mean(LLM v2 graded, NegEx+TF-IDF), or LLM v1); verified labels\n"
                 "replace them for verified training studies (weight x2). 30 epochs, 64 windows/study, batch 64.\n"
                 "5 folds x 3 seeds; gold_auc = macro AUC vs the 41 non-holdout verified studies (out-of-fold);\n"
                 "seed-ensemble = AUC of the 3-seed averaged prediction; source_auc = AUC vs the training-label\n"
                 "source on all non-holdout studies (not comparable across label sources).\n"
                 "Best linear probe on the same features (section 3/7): 0.835.\n\n")
        a = pd.read_csv(ac)
        s.append(a[["config", "init", "loss", "per_label", "labels", "gold_auc_mean", "gold_auc_sd",
                    "gold_auc_seed_ensemble", "source_auc_mean"]].round(3).to_string(index=False) + "\n\n")
        pl = R / "attention_classifier_per_label.csv"
        if pl.exists():
            s.append("Per-finding AUC (seed-ensemble predictions, 41 studies):\n")
            s.append(pd.read_csv(pl, index_col=0).round(3).to_string() + "\n\n")
        s.append("scratch_asl 95% bootstrap CI of macro AUC (41 studies, 2000 resamples): [0.811, 0.895].\n"
                 "Post-hoc (chosen after seeing per-finding results, so optimistic): rank-average of scratch_asl and\n"
                 "llmv1_labels predictions = 0.868.\n\n"
                 "Findings: (1) the trained attention classifier beats the linear probe (0.85-0.86 vs 0.835) and\n"
                 "reaches the proposal's 0.85 target on the dev set; (2) per-finding attention > shared attention\n"
                 "(0.855 vs 0.836); (3) asymmetric loss ~ BCE (0.855 vs 0.852) and aligned init ~ scratch (0.850)\n"
                 "-- with ~3,500 labelled studies alignment does not help, consistent with section 5; (4) effusion\n"
                 "is predicted from images far better (0.94-0.97) than from reports (0.63-0.73) - the verified\n"
                 "labels look image-based; (5) label source changes WHICH findings are good: ensemble labels -> ACL,\n"
                 "MCL, lateral meniscus; LLM v1 labels -> contusion (0.91 vs 0.80), fracture (0.89 vs 0.78).\n")

    # ---------------------------------------------------------------- label sources: CV + holdout
    lh = R / "label_source_cv_holdout.csv"
    if lh.exists():
        s.append(section("9. LABEL SOURCES -> ATTENTION CLASSIFIER: 5-FOLD CV AND HOLDOUT TEST (RQ1)"))
        s.append("Model: per-finding attention, asymmetric loss, frozen RadImageNet [-1,1] features (section 8 setup).\n"
                 "Only the training labels change. CV = pooled out-of-fold macro AUC on the 41 dev verified studies\n"
                 "(mean ± sd over 3 seeds). HOLDOUT = macro AUC on the 17 untouched verified studies, predictions\n"
                 "averaged over the 15 fold models (5 folds x 3 seeds); 95% bootstrap CI (2000 resamples).\n\n")
        h = pd.read_csv(lh)
        s.append(h[["labels", "gold_auc_mean", "gold_auc_sd", "gold_auc_seed_ensemble", "holdout_auc",
                    "holdout_ci_lo", "holdout_ci_hi"]].round(3).to_string(index=False) + "\n")
        s.append("\nFindings: LLM labels (v1 0.851, v2 graded 0.853 holdout) train a far better image model than\n"
                 "NegEx+TF-IDF (0.741 holdout, CI barely overlapping) - LLM-derived supervision wins RQ1 downstream.\n"
                 "CV and holdout agree within ~0.01 for the LLM sources, so the dev-set tuning did not inflate them.\n"
                 "Adding NegEx to v2 (ensemble) does not help the image model (0.830 holdout). v1 vs v2 graded are\n"
                 "indistinguishable downstream despite v2's better direct label AUC. All holdout CIs are wide\n"
                 "(~±0.07) with 17 studies. Proposal target (Macro-AUC >= 0.85) reached on the holdout by both LLM sources.\n")

    # ---------------------------------------------------------------- backbones with the attention classifier
    bfiles = sorted(R.glob("backbone_*.csv"))
    if bfiles:
        s.append(section("10. CNN vs ViT BACKBONES WITH THE ATTENTION CLASSIFIER (CV + HOLDOUT)"))
        s.append("Same setup as section 9 (per-finding attention, asymmetric loss, frozen window features); only the\n"
                 "backbone changes. CV = 41 dev verified studies (mean of 3 seeds), HOLDOUT = 17 studies [95% CI].\n\n")
        b = pd.concat([pd.read_csv(f) for f in bfiles])
        b["backbone"] = b.backbone.map(NAMES).fillna(b.backbone)
        s.append(b[["backbone", "labels", "gold_auc_mean", "gold_auc_sd", "holdout_auc", "holdout_ci_lo",
                    "holdout_ci_hi"]].round(3).to_string(index=False) + "\n")
        s.append("\nFindings: RadImageNet ResNet-50 ([-1,1]) ~0.85-0.86 vs 0.71-0.76 for every other backbone, in CV\n"
                 "and holdout. Same architecture, RadImageNet vs ImageNet weights: +0.10 -> medical pretraining is the\n"
                 "largest single factor. No advantage for ViTs (BiomedCLIP ~ ImageNet CNN; DINOv2 weakest). The gap\n"
                 "is larger with the attention classifier than with the linear probe (section 3).\n")

    # ---------------------------------------------------------------- fine-tuning
    ffiles = sorted(R.glob("finetune_*.csv"))
    if ffiles:
        s.append(section("11. END-TO-END FINE-TUNING: RadImageNet ResNet-50 (CNN) vs BiomedCLIP ViT-B/16"))
        s.append("CNN: conv1-layer3 frozen, layer4 trained. ViT: last 2 transformer blocks + final norm trained.\n"
                 "Both: per-finding attention head trained on random 3-slice windows (32 per\n"
                 "study, 8 studies/step, random scale-crop + intensity jitter, BatchNorm statistics frozen); head\n"
                 "warm-started on stored features; LLM v2 graded labels, asymmetric loss. 5-fold CV (41) + holdout (17,\n"
                 "mean of the 5 fold models). Frozen-feature reference (section 9): CV 0.857, holdout 0.853.\n\n")
        f = pd.concat([pd.read_csv(x) for x in ffiles])
        if "lr_backbone" in f:
            f["lr_backbone"] = f.lr_backbone.map(lambda v: "2e-05" if pd.isna(v) else f"{v:g}")
        if "backbone" in f:
            f["backbone"] = f.backbone.fillna("radimagenet_r50@pm1")
        cols = [c for c in ["model", "backbone", "lr_backbone", "epochs", "cv_gold_auc", "holdout_auc", "holdout_ci_lo",
                            "holdout_ci_hi"] if c in f]
        s.append(f[cols].round(3).to_string(index=False) + "\n")
        s.append("\n(first row without lr_backbone: lr 2e-5, 4 epochs - training loss barely moved.)\n"
                 "Finding: fine-tuning layer4 (lr 1e-4, 8 epochs) gives CV 0.867 / holdout 0.858 vs 0.857 / 0.853\n"
                 "frozen: a small, consistent gain, well inside the confidence intervals of 41 / 17 studies.\n"
                 "BiomedCLIP ViT with the same recipe: CV 0.789 / holdout 0.805, up from 0.753 / 0.763 frozen (section\n"
                 "10) - the ViT gains more from fine-tuning (+0.04) but stays clearly below the fine-tuned CNN (-0.08\n"
                 "CV, -0.05 holdout). Medical CNN pretraining remains the dominant factor after fine-tuning.\n")

    # ---------------------------------------------------------------- evaluation of the best model
    if (R / "eval_calibration.csv").exists():
        s.append(section("12. EVALUATION OF THE BEST MODEL (fine-tuned RadImageNet, LLM v2 graded, lr 1e-4, 8 ep)"))
        s.append("12a. Calibration: one global temperature + bias fitted on the dev41 out-of-fold predictions,\n"
                 "applied unchanged to the holdout. Figure: eval_reliability.png\n\n")
        c = pd.read_csv(R / "eval_calibration.csv")
        s.append(c.round(3).to_string(index=False) + "\n")
        s.append("\nRaw model over-predicts positives (mean prob 0.54 vs gold prevalence 0.35; asymmetric loss +\n"
                 "label-source shift). Scaling cuts ECE ~5x on the untouched holdout; AUC (ranking) is unchanged.\n\n")
    if (R / "eval_attention.csv").exists():
        s.append("12b. Attention by plane (out-of-fold, 636 studies). enrich = attention share / window share\n"
                 "(>1 preferred, <1 avoided). Figure: eval_attention_planes.png\n\n")
        a = pd.read_csv(R / "eval_attention.csv")
        cols = ["finding", "enrich_sagittal", "enrich_coronal", "enrich_axial", "att_fluid fat-sat", "att_central_third"]
        s.append(a[[c for c in cols if c in a]].round(2).to_string(index=False) + "\n")
        s.append("\nClinically plausible: effusion, PF OA, Baker's prefer axial; MCL avoids sagittal; lateral meniscus\n"
                 "prefers sagittal. ACL prefers axial (radiologists use sagittal) - a possible shortcut. Central third\n"
                 "of each series gets ~0.42 of attention vs 0.32 of windows. All fluid-sensitive series in the data are\n"
                 "fat-suppressed, so 'fluid' without fat-sat has no windows.\n\n")
        s.append("12c. Grad-CAM (layer4, fold-0 model, top-3 attended windows of gold-positive holdout studies;\n"
                 "eval_gradcam.png): effusion -> suprapatellar recess fluid; ACL -> intercondylar notch; medial\n"
                 "meniscus -> medial joint line (coronal); contusion -> tibial plateau, with one off-bone spot.\n"
                 "Mostly correct anatomy, coarse localisation (7x7 layer4 grid).\n\n")
    if (R / "eval_profile.csv").exists():
        s.append("12d. GPU profile (RTX 3080 Ti; '(log)' = taken from the run logs)\n\n")
        pr = pd.read_csv(R / "eval_profile.csv", index_col=0)
        pr["value"] = pr.value.map(lambda v: f"{float(v):.3g}" if v.replace(".", "", 1).isdigit() else v)
        s.append(pr.to_string(header=False) + "\n")
        s.append("\nInference ~0.07 s per study (157 windows) in 1.1 GB -> deployable on a modest GPU. The cost of\n"
                 "the pipeline is dominated by LLM labelling (~3 h for 4,407 reports) and DICOM caching, not the model.\n")

    # ---------------------------------------------------------------- label fusion
    fz = OUT / "label_fusion" / "gold_eval.csv"
    if fz.exists():
        s.append(section("13. RELIABILITY-WEIGHTED LABEL FUSION (Dawid-Skene EM, per finding x language)"))
        s.append("Each labeller (LLM v1, LLM v2, NegEx 4-state outputs; TF-IDF in 4 quantile bins) gets a confusion\n"
                 "matrix per finding x report language (shrunk to the finding-level pooled one); the true label is\n"
                 "latent and fitted by EM without any verified labels. Macro AUC of the posterior vs verified labels:\n\n")
        s.append(pd.read_csv(fz).round(3).to_string(index=False) + "\n")
        rel = pd.read_csv(OUT / "label_fusion" / "reliability.csv")
        s.append("\nLearned sensitivity P(says 'present' | truly present), mean over findings, by report language:\n\n")
        s.append(rel.pivot_table(index="labeller", columns="language", values="sensitivity").round(2).to_string()
                 + "\n")
        s.append("\nLearned false-positive rate P(says 'present' | truly absent):\n\n")
        s.append(rel.pivot_table(index="labeller", columns="language", values="false_pos_rate").round(3).to_string()
                 + "\n")
        mf = R / "label_fusion_cv_holdout.csv"
        if mf.exists():
            s.append("\nFused labels as attention-classifier targets (section 9 setup, 3 seeds; CV on dev41, holdout 17):\n\n")
            m = pd.concat([pd.read_csv(R / "label_source_cv_holdout.csv"), pd.read_csv(mf)])
            s.append(m[["config", "gold_auc_mean", "gold_auc_sd", "holdout_auc", "holdout_ci_lo", "holdout_ci_hi"]]
                     .round(3).to_string(index=False) + "\n")
        s.append(FUSION_NOTE)

    # ---------------------------------------------------------------- image-guided label refinement
    rz = OUT / "label_refine" / "gold_eval.csv"
    if rz.exists():
        s.append(section("14. EVIDENCE-AWARE IMAGE-GUIDED LABEL REFINEMENT (idea A)"))
        s.append("Round 0: attention classifier trained on report labels only (no verified labels), 5-fold cross-\n"
                 "fitted -> out-of-fold image probability per study, Platt-calibrated per finding on explicitly\n"
                 "stated findings. Refined label = c*report + (1-c)*image, trust c fixed in advance: explicit\n"
                 "present/absent 0.9, not_mentioned 0.6, uncertain 0.3, -0.2 if NegEx contradicts the LLM.\n"
                 "Round 1: retrain on refined labels (section 9 setup). Verified labels never enter round 0.\n\n"
                 "Label quality vs the 41 dev verified studies (macro AUC):\n\n")
        s.append(pd.read_csv(rz).round(3).to_string(index=False) + "\n")
        s.append("\nHow much the labels moved, by LLM v2 evidence type (dev studies):\n\n")
        s.append(pd.read_csv(OUT / "label_refine" / "changes.csv").round(3).to_string(index=False) + "\n")
        mf = R / "label_refine_cv_holdout.csv"
        if mf.exists():
            s.append("\nRefined labels as classifier targets (3 seeds; CV dev41, holdout 17):\n\n")
            m = pd.concat([pd.read_csv(R / "label_source_cv_holdout.csv"), pd.read_csv(R / "label_fusion_cv_holdout.csv"),
                           pd.read_csv(mf)])
            s.append(m[["config", "gold_auc_mean", "gold_auc_sd", "holdout_auc", "holdout_ci_lo", "holdout_ci_hi"]]
                     .round(3).to_string(index=False) + "\n")
        s.append("\nFindings: (1) refinement gives the best labels so far: 0.834 -> 0.895 (LLM v2) and 0.873 -> 0.905\n"
                 "(fused), above the plain ensemble (0.876). The image evidence mainly raises 'not_mentioned'\n"
                 "findings (mean +0.15, 36-44% moved by >0.2) - reports omit findings that are visible on the scan;\n"
                 "explicitly stated findings barely move. (2) Retraining on refined labels: CV 0.865 vs 0.857 (v2)\n"
                 "/ 0.862 (fused), holdout unchanged (0.849-0.856 vs 0.853-0.858), all inside the CIs. The labels\n"
                 "improve a lot but the image model only a little: the added information comes from the same\n"
                 "kind of model (self-distillation), so round 1 mostly re-learns round 0. Refined labels are most\n"
                 "useful as better training targets for a different / stronger model or as a label-cleaning tool.\n")

    # ---------------------------------------------------------------- slice-sequence (through-plane context)
    sq = R / "slice_sequence.csv"
    if sq.exists():
        s.append(section("15. 2.5D + SLICE-SEQUENCE MODEL (through-plane context, frozen features)"))
        s.append("Each series kept as an ordered slice sequence: slice-position embedding (16 bins) and, for\n"
                 "slice_tf, a 2-layer transformer across the slices of each series before the per-finding\n"
                 "attention. Training: up to 6 random series per study, all slices. LLM v2 graded labels, ASL, 3\n"
                 "seeds; same folds/holdout as section 9 (baseline asl_llm_v2_graded: CV 0.857 / holdout 0.853).\n\n")
        s.append(pd.read_csv(sq).round(3).to_string(index=False) + "\n")
        s.append("\nPer-finding AUC on all 58 verified studies (out-of-fold dev + holdout):\n\n")
        s.append(pd.read_csv(R / "slice_sequence_per_finding.csv", index_col=0).round(3).to_string() + "\n")
        s.append("\nFindings: the slice transformer HURTS (CV 0.793, larger seed variance; effusion 0.96 -> 0.80,\n"
                 "synovitis, MCL, lateral meniscus drop). The position-only control matches the baseline (CV 0.860 /\n"
                 "holdout 0.851), so the drop comes from the transformer, not the series-wise batching. Small\n"
                 "per-finding gains with position only (ACL 0.83 -> 0.87, MCL 0.78 -> 0.80) are within noise.\n"
                 "Likely reason: each window feature is already globally pooled, so WHERE in the slice a structure\n"
                 "is has been lost before the sequence model sees it - a transformer over pooled vectors cannot\n"
                 "track a ligament from slice to slice and instead overfits the noisy labels. Real through-plane\n"
                 "modelling would need spatial feature maps (end-to-end 2.5D/3D), far more compute; given that\n"
                 "every variant since section 9 sits within +-0.01 of 0.857 and the 58-study CIs are +-0.06, the\n"
                 "evaluation can no longer separate such models.\n")

    out = R / "RESULTS.txt"
    out.write_text("".join(s))
    print(out)


if __name__ == "__main__":
    main()
