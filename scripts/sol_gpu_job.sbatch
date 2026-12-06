#!/bin/bash
# DePlot or Qwen over one source, split across 4 array tasks (shards).
#   mkdir -p logs        # once: Slurm will not create the log folder itself
#   sbatch --export=ALL,STEP=deplot,SOURCE=chartqa scripts/sol_gpu_job.sbatch
#   sbatch --export=ALL,STEP=qwen,SOURCE=crbench   scripts/sol_gpu_job.sbatch
#   sbatch --export=ALL,STEP=qwen_meta,SOURCE=crbench --array=0 scripts/sol_gpu_job.sbatch
#
# Defaults are for CSE 576 course accounts (QoS "class", public partition): at most
# 2 running and 10 queued jobs per user, 24 h per job, 960 GPU-minutes across your
# running jobs. Two 1-GPU jobs of 8 h use exactly 960, so "%2" runs two shards at a time.
# Each array task counts as a queued job: keep the total you submit at 10 or fewer.
# The scripts skip charts that are already done, so a TIMEOUT just means submit again.
# Research (public) accounts: sbatch -p htc -q public -t 0-4 ... (overrides these lines).
#SBATCH -J qacr-gpu
#SBATCH -p public
#SBATCH -q class
#SBATCH -t 0-8
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --array=0-3%2
#SBATCH -o logs/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sol_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

EXTRA=()
case "${STEP:?set STEP=deplot, qwen or qwen_meta}" in
  deplot)    MOD=qacr.preprocess.deplot ;;
  qwen)      MOD=qacr.preprocess.qwen_describe ;;
  qwen_meta) MOD=qacr.preprocess.qwen_describe; EXTRA=(--prompt metadata) ;;
  *) echo "unknown STEP=$STEP"; exit 1 ;;
esac

SKIP=()
[ -f data/processed/excluded_charts.txt ] && SKIP=(--skip-excluded)

#python -m "$MOD" --source "${SOURCE:?set SOURCE}" "${EXTRA[@]}" "${SKIP[@]}" \
 # --shard "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}" \
 # ${QACR_ARGS:-}

/home/ntaneja3/.conda/envs/qacr/bin/python -m "$MOD" --source "${SOURCE:?set SOURCE}" "${EXTRA[@]}" "${SKIP[@]}" \

  --shard "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}" \

  ${QACR_ARGS:-}
