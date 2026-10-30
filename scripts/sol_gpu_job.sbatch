#!/bin/bash
# DePlot or Qwen over one source, split across 4 array tasks (shards).
#   mkdir -p logs        # once: Slurm will not create the log folder itself
#   sbatch --export=ALL,STEP=deplot,SOURCE=chartqa scripts/sol_gpu_job.sbatch
#   sbatch --export=ALL,STEP=qwen,SOURCE=crbench   scripts/sol_gpu_job.sbatch
#   sbatch --export=ALL,STEP=qwen_meta,SOURCE=crbench --array=0 scripts/sol_gpu_job.sbatch
#
# htc: up to 4 h per job, never preempted, usually starts soonest. The scripts skip
# charts that are already done, so if a shard hits the 4 h limit, submit it again.
# For longer jobs use "-p public -t 1-0". With a course (class) account, add
# "-q class": at most 2 running jobs, so the other array tasks simply wait their turn.
#SBATCH -J qacr-gpu
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-4
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --array=0-3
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

python -m "$MOD" --source "${SOURCE:?set SOURCE}" "${EXTRA[@]}" "${SKIP[@]}" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}" \
  ${QACR_ARGS:-}
