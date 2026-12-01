# Knee MRI abnormality detection with report-derived labels

Code for our entry to the RSNA 2026 Knee Abnormality Detection challenge (modern deep learning track).
The task is to predict 12 findings per knee MRI study: ACL, MCL, medial and lateral meniscus tears,
medial, lateral and patellofemoral OA, effusion, synovitis, Baker's cyst, bone contusion and fracture.

The training set has 4,407 studies but only 58 of them carry expert labels. Everything else has to be
learned from the free-text radiology reports, which are written in 9 languages. So the project has two
parts: turning reports into labels, and training an image model on those labels.

## Approach

### Labels from reports

- An LLM (Qwen2.5-7B-Instruct, 4-bit) reads each report and returns a state (present, uncertain,
  absent, not mentioned) and a severity for every finding. These are mapped to soft targets fixed in
  advance: present 0.7 to 1.0 depending on severity, uncertain 0.5, not mentioned 0.15, absent 0.
- As a second labeller we wrote NegEx-style rules for 9 languages (finding terms plus negation and hedge
  cues) and a TF-IDF + logistic regression model trained on the cases the rules were sure about. The
  classifier fills in findings the rules missed. Predictions are cross-fitted over 5 folds.
- We also tried combining the two labellers and correcting labels with out-of-fold image predictions.
  This made the labels more accurate but did not improve the classifier trained on them, so the final
  model uses the LLM labels alone.

### Image model

- Each DICOM series is sorted by slice position, flipped into a fixed orientation per plane, scaled to
  0-255 per series (0.5/99.5 percentiles), resampled to 0.6 mm pixels and cropped to 256 x 256. At most 32
  slices are kept per series.
- Every slice and its two neighbours form a 3-channel window (about 157 windows per study, all series and
  planes together).
- Windows go through a ResNet-50 pretrained on RadImageNet. Inputs are scaled to [-1, 1]; ImageNet
  normalisation performs much worse with these weights. Only the last stage (layer4) is fine-tuned.
- Learned plane and sequence embeddings are added to each window vector. A gated attention pooling layer
  (Ilse et al., 2018) with a separate attention head per finding picks the windows that matter for that
  finding, and a linear head per finding gives the logit.
- Loss: asymmetric loss (clip 0.05, gamma- = 2) on the soft targets. The few verified studies inside the
  training folds use their expert labels with weight 2.
- Probabilities are calibrated afterwards with a single temperature and bias fitted on the dev set.

## Evaluation

The 58 verified studies are split into 41 dev and 17 held-out studies. The remaining studies are split
into 5 folds, with the dev studies spread across them. The CV score is macro AUC over the 41 dev studies
using out-of-fold predictions. The 17 held-out studies are never used for training or model selection.
Holdout confidence intervals are 95% bootstrap intervals. With 17 studies they are wide, so differences
of about 0.02 between runs should be read as noise.

## Results

Main model comparison (macro AUC):

| Encoder | CV (41) | Holdout (17) |
|---|---|---|
| DINOv2 ViT-B/14, frozen | 0.723 | 0.709 |
| BiomedCLIP ViT-B/16, frozen | 0.753 | 0.763 |
| ImageNet ResNet-50, frozen | 0.761 | 0.752 |
| RadImageNet ResNet-50, frozen | 0.857 | 0.853 |
| RadImageNet ResNet-50, layer4 fine-tuned | 0.867 | 0.858 [0.79, 0.92] |

Label quality, scored directly against the 41 dev expert labels (no model trained):

| Labels | Macro AUC |
|---|---|
| NegEx rules alone | 0.79 |
| NegEx + TF-IDF classifier | 0.827 |
| LLM, state only | 0.805 |
| LLM, state + severity (used for training) | 0.834 |
| Average of LLM and NegEx + TF-IDF | 0.876 |
| Combined labels corrected with image predictions | 0.905 |

Training the frozen-feature model on the 0.905 labels gave 0.865 CV / 0.856 holdout, against 0.857 /
0.853 with the LLM labels.

Ablations, frozen-feature model, CV / holdout:

| Setting | CV | Holdout |
|---|---|---|
| All planes | 0.857 | 0.853 |
| No sagittal | 0.810 | 0.866 |
| No coronal | 0.866 | 0.836 |
| No axial | 0.855 | 0.824 |
| Sagittal only | 0.849 | 0.824 |
| Coronal only | 0.801 | 0.814 |
| Axial only | 0.776 | 0.814 |
| Mean pooling instead of attention | 0.812 | 0.817 |
| Max pooling instead of attention | 0.821 | 0.841 |
| Trained on English-report studies only | 0.856 | 0.820 |
| Random subset of the same size | 0.833 | 0.843 |

A NegEx + TF-IDF labeller built only from English reports reached 0.635 AUC on non-English reports
(0.52 for Bulgarian, 0.57 for Greek), compared with 0.763 for the multilingual version.

Comparison with the classical radiomics baseline built by Aashish Anand (CatBoost on hand-crafted
features). For a fair comparison our model was retrained on the same supervision: NegEx explicit
present/absent labels only, with verified studies left out of training.

| Model | Dev (41) | Holdout (17) |
|---|---|---|
| Radiomics + CatBoost | 0.661 | 0.527 |
| Ours, same labels | 0.801 | 0.788 |
| Ours, final model | 0.867 | 0.858 |

Calibration on the holdout: ECE went from 0.23 to 0.05 and Brier score from 0.20 to 0.14 after
temperature scaling. Inference takes 0.07 s per study on an RTX 3080 Ti with 1.07 GB peak GPU memory.

## Repository layout

Scripts in `modern/` are numbered in the order they are run.

| Script | Purpose |
|---|---|
| `00_inspect_data.py` | dataset statistics |
| `01_build_cache.py` | DICOM to cached uint8 volumes (`src/dicom.py` does the per-series work) |
| `02_make_splits.py` | holdout and 5-fold split |
| `03_llm_labels.py`, `03b_llm_labels_v2.py` | LLM report labelling (v2 adds severity) |
| `04_check_loader.py` | loader check; saves montages to verify orientation |
| `05_extract_features.py` | window features for each pretrained encoder |
| `06_probe_baseline.py` | linear probe baselines |
| `07_align.py` | image-report contrastive alignment; its window index is reused by later steps |
| `08_label_efficiency.py` | label-efficiency curves: does alignment help when labels are scarce |
| `09_negex_labels.py` | multilingual NegEx + TF-IDF labels (`src/negex.py`, `src/lang.py`) |
| `10_compare_label_sources.py` | label sources compared against verified labels and as training targets |
| `11_attention_classifier.py` | attention model on frozen features, label sources and ablations |
| `12_finetune.py` | end-to-end fine-tuning of layer4 |
| `13_evaluate.py` | calibration, attention by plane, Grad-CAM |
| `14_label_fusion.py`, `15_label_refine.py` | label combination and image-based label correction |
| `16_slice_sequence.py` | slice-sequence model across neighbouring windows (experiment) |
| `17_english_transfer.py` | English-only labeller applied to other languages |
| `run_*.sh` | batch scripts used on our Slurm cluster |

## Running

Download the competition data with `kagglehub` using your own Kaggle token. Paths are read from the
environment variables `KNEE_DATA` (competition data), `KNEE_WORK` (large node-local files such as the
cache and features) and `KNEE_OUT` (results); the defaults in `modern/src/common.py` point to our cluster.
RadImageNet weights are fetched from the Hugging Face Hub (`Lab-Rasool/RadImageNet`).

```
pip install -r requirements.txt
cd modern
python 01_build_cache.py --workers 8
python 02_make_splits.py
python 03b_llm_labels_v2.py
python 09_negex_labels.py
python 05_extract_features.py --models radimagenet_r50@pm1
python 11_attention_classifier.py --configs asl_llm_v2_graded
python 12_finetune.py --labels llm_v2_graded --lr_backbone 1e-4 --epochs 8
python 13_evaluate.py
```

The cache takes about 43 GB. Fine-tuning takes about 9 minutes per fold on one RTX 3080 Ti.

Competition data and anything derived from it (labels, predictions, report text) are not included, in
line with the challenge rules.

## Team

Prateek Singh (modern track) and Aashish Anand (classical radiomics and NegEx), IIIT Hyderabad.
