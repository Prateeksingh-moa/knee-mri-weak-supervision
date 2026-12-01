#!/bin/bash
# Plane ablation with the final labels (LLM v2 graded): which views does the model need?
# Rebuilds the node-local data (download -> cache -> RadImageNet[-1,1] features), then
#   (a) frozen-feature attention MIL (asl_llm_v2_graded, 3 seeds) for every plane subset
#   (b) the best model (layer4 fine-tune, lr 1e-4, 8 epochs) for all / drop-one / axial-only.
# Resumable: finished steps are skipped. Runs ONLY on gnode095, inside the held allocation:
#   srun --jobid=99008 --overlap bash run_plane_ablation.sh > logs/plane_ablation.log 2>&1
set -u
[ "$(hostname)" = "gnode095" ] || { echo "refusing to run on $(hostname): expected gnode095"; exit 1; }
cd /home2/prateek.singh/SMAI/modern
source ~/miniconda3/etc/profile.d/conda.sh
export HF_HOME=/ssd_scratch/prateek.singh/hf_cache PYTHONUNBUFFERED=1
DATA=/ssd_scratch/prateek.singh/kaggle_cache/competitions/rsna-knee-abnormality-detection
FEATS=/ssd_scratch/prateek.singh/knee_features
say() { echo "[$(date '+%F %T')] $*"; }

# 1. data (same download script as the original run)
if [ ! -f "$DATA/train.csv" ]; then
    say "downloading dataset (~247 GB) to $DATA"
    conda activate torch_env
    (cd /home2/prateek.singh/SMAI && python3 -u download_dataset.py) > logs/plane_ablation_download.log 2>&1
    [ -f "$DATA/train.csv" ] || { say "download FAILED - see logs/plane_ablation_download.log"; df -h /ssd_scratch; exit 1; }
fi
say "data ready: $(du -sh $DATA | cut -f1)"
conda activate knee
set -eo pipefail

# 2. cache (series_meta.csv is rewritten: keep the original and compare)
[ -f outputs/series_meta_orig_20261126.csv ] || cp outputs/series_meta.csv outputs/series_meta_orig_20261126.csv
if [ ! -f /ssd_scratch/prateek.singh/knee_work/cache.done ]; then
    say "building cache"
    python 01_build_cache.py --workers 9 > logs/plane_ablation_cache.log 2>&1
    touch /ssd_scratch/prateek.singh/knee_work/cache.done
fi
python - <<'EOF'
import pandas as pd
a, b = pd.read_csv("outputs/series_meta_orig_20261126.csv"), pd.read_csv("outputs/series_meta.csv")
k = ["StudyInstanceUID", "SeriesInstanceUID"]
m = a.merge(b, on=k, suffixes=("_o", "_n"))
diff = {c: int((m[c + "_o"].astype(str) != m[c + "_n"].astype(str)).sum()) for c in a.columns if c not in k and c + "_n" in m}
print("series_meta check: orig", len(a), "new", len(b), "matched", len(m), "columns differing:", {c: v for c, v in diff.items() if v})
EOF

# 3. features (only the backbone the final model uses)
if [ ! -f $FEATS/radimagenet_r50@pm1/feats.npy ]; then
    say "extracting features"
    python 05_extract_features.py --models radimagenet_r50@pm1 --workers 9 > logs/plane_ablation_extract.log 2>&1
fi

# 4a. frozen-feature MIL, every plane subset (fast, 3 seeds)
for P in "sagittal coronal axial" "coronal axial" "sagittal axial" "sagittal coronal" "axial" "coronal" "sagittal"; do
    tag=${P// /+}
    [ -f outputs/results/plane_ablation_mil_${tag}.csv ] && continue
    say "MIL planes=$tag"
    python 11_attention_classifier.py --configs asl_llm_v2_graded --planes $P --out plane_ablation_mil_${tag} \
        > logs/plane_ablation_mil_${tag}.log 2>&1
done

# 4b. best model (fine-tuned), all planes as same-run control, drop-one, axial only
for P in "sagittal coronal axial" "coronal axial" "sagittal axial" "sagittal coronal" "axial"; do
    tag=${P// /+}
    [ -f outputs/results/finetune_llm_v2_graded_planes_${tag}.csv ] && continue
    say "finetune planes=$tag"
    python 12_finetune.py --labels llm_v2_graded --lr_backbone 1e-4 --epochs 8 --workers 9 --planes $P \
        --tag _planes_${tag} > logs/plane_ablation_ft_${tag}.log 2>&1
done
say "plane ablation finished"
