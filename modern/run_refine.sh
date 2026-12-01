#!/bin/bash
# idea A: round 0 + refinement, then round 1 (CV + holdout)
source ~/miniconda3/etc/profile.d/conda.sh && conda activate knee
cd /home2/prateek.singh/SMAI/modern
hostname
python 15_label_refine.py && \
python 11_attention_classifier.py --configs asl_refine_v2 asl_refine_ds --out label_refine_cv_holdout
echo REFINE_DONE
