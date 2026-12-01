#!/bin/bash

#SBATCH -A neuro
#SBATCH -p ihub
#SBATCH -J knee_pipe
#SBATCH --nodelist=gnode105
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=3G
#SBATCH --time=90:00:00
#SBATCH --output=/home2/prateek.singh/SMAI/modern/logs/pipeline_%j.txt

# Waits for the download job, runs the data pipeline, then keeps the allocation for interactive use:
#   srun --jobid=<this job> --overlap --pty bash
cd /home2/prateek.singh/SMAI/modern
bash run_after_download.sh 40972
echo "[$(date)] pipeline script exited; holding allocation"
python3 -u -c "import threading; threading.Event().wait()"
