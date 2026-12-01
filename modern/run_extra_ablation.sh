#!/bin/bash
# Language + pooling ablations (frozen-feature MIL, asl_llm_v2_graded, all planes, 3 seeds).
# Baseline = outputs/results/plane_ablation_mil_sagittal+coronal+axial.csv (same model, attention, all studies).
# Waits for run_plane_ablation.sh to finish (same GPU). Runs ONLY on gnode095:
#   srun --jobid=99008 --overlap bash run_extra_ablation.sh > logs/extra_ablation.log 2>&1
set -u
[ "$(hostname)" = "gnode095" ] || { echo "refusing to run on $(hostname): expected gnode095"; exit 1; }
cd /home2/prateek.singh/SMAI/modern
source ~/miniconda3/etc/profile.d/conda.sh
conda activate knee
export PYTHONUNBUFFERED=1
say() { echo "[$(date '+%F %T')] $*"; }
say "waiting for plane ablation"
until grep -q "plane ablation finished" logs/plane_ablation.log; do
    pgrep -f run_plane_ablation.sh > /dev/null || { say "plane ablation not running and not finished - starting anyway"; break; }
    sleep 300
done
for opt in "--pool mean" "--pool max" "--train_subset en" "--train_subset matched_en"; do
    tag=$(echo "$opt" | sed 's/--//; s/ /-/; s/_subset//')
    [ -f outputs/results/ablation_mil_${tag}.csv ] && continue
    say "MIL $opt"
    python 11_attention_classifier.py --configs asl_llm_v2_graded $opt --out ablation_mil_${tag} \
        > logs/ablation_mil_${tag}.log 2>&1 || say "FAILED: $opt (see logs/ablation_mil_${tag}.log)"
done
say "extra ablation finished"
