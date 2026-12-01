#!/bin/bash
# Waits for the Kaggle download job to finish, then runs the modern-track data pipeline.
# Launched inside the held allocation:  srun --jobid=<HOLD_JOB> --overlap bash run_after_download.sh <DOWNLOAD_JOB>
set -u
DL_JOB=${1:-40972}
cd /home2/prateek.singh/SMAI/modern
source ~/miniconda3/etc/profile.d/conda.sh
conda activate knee
export HF_HOME=/ssd_scratch/prateek.singh/hf_cache
export PYTHONUNBUFFERED=1
DATA=/ssd_scratch/prateek.singh/kaggle_cache/competitions/rsna-knee-abnormality-detection
mkdir -p outputs logs

echo "[$(date)] host=$(hostname) waiting for download job $DL_JOB"
while squeue -h -j "$DL_JOB" 2>/dev/null | grep -q .; do sleep 120; done
echo "[$(date)] download job finished"

if ! grep -q "Path to competition files" /home2/prateek.singh/SMAI/download_dataset.txt || [ ! -f "$DATA/train.csv" ]; then
    echo "[$(date)] download/extraction did NOT complete - see download_dataset.txt. Stopping."
    df -h /ssd_scratch
    exit 1
fi
df -h /ssd_scratch

set -eo pipefail
python 00_inspect_data.py 2>&1 | tee logs/00_inspect.log
python 02_make_splits.py 2>&1 | tee logs/02_splits.log

# CPU-bound cache build and GPU-bound LLM labelling run side by side
python 01_build_cache.py --workers 8 > logs/01_cache.log 2>&1 &
CACHE_PID=$!
python 03_llm_labels.py > logs/03_llm.log 2>&1 &
LLM_PID=$!

wait $CACHE_PID && echo "[$(date)] cache done" || echo "[$(date)] cache FAILED (see logs/01_cache.log)"
python 04_check_loader.py > logs/04_check.log 2>&1 && echo "[$(date)] loader check done" || echo "[$(date)] loader check FAILED"
wait $LLM_PID && echo "[$(date)] LLM labels done" || echo "[$(date)] LLM labels FAILED (see logs/03_llm.log)"
echo "[$(date)] pipeline finished"
