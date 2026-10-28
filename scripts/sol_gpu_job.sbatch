#!/bin/bash
# GPU job for the offline passes on ASU's Sol cluster, split over 4 array tasks.
#   sbatch --export=STEP=qwen,SOURCE=crbench scripts/sol_gpu_job.sbatch
#   sbatch --export=STEP=deplot,SOURCE=chartqa scripts/sol_gpu_job.sbatch
# The partition, QOS and module lines below are placeholders: check the Sol
# documentation (or ask the TA) for the right values for your allocation.
#SBATCH -J qacr-%x
#SBATCH -p general
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-08:00
#SBATCH --array=0-3
#SBATCH -o logs/%x_%A_%a.out

set -euo pipefail
module load mamba/latest
source activate qacr
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

case "$STEP" in
  deplot) MOD=qacr.preprocess.deplot ;;
  qwen)   MOD=qacr.preprocess.qwen_describe ;;
  *) echo "STEP must be deplot or qwen"; exit 1 ;;
esac

python -m "$MOD" --source "$SOURCE" --skip-excluded \
  --shard "$SLURM_ARRAY_TASK_ID" --num-shards "${SLURM_ARRAY_TASK_COUNT:-4}"
