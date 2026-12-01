#!/bin/bash
# Attention classifier (per-finding attention + ASL) on every backbone, LLM v2 graded and LLM v1 labels.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate knee
export PYTHONUNBUFFERED=1
cd /home2/prateek.singh/SMAI/modern
for bb in radimagenet_r50@pm1 imagenet_r50 biomedclip_vitb16 dinov2_vitb14; do
  python 11_attention_classifier.py --backbone "$bb" --configs asl_llm_v2_graded asl_llm_v1 --out "backbone_${bb}"
done
