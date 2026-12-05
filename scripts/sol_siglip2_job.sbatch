#!/bin/bash
#SBATCH -J qacr-siglip2
#SBATCH -p public
#SBATCH -q class
#SBATCH -t 0-4
#SBATCH -G a100.20gb:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH --array=0-3%2
#SBATCH -o logs/siglip2/%x_%A_%a.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/sol_env.sh

export HF_HOME="/scratch/${USER}/hf-cache"

mkdir -p "$HF_HOME"
mkdir -p "/scratch/${USER}/siglip2-cache"
mkdir -p logs/siglip2

nvidia-smi --query-gpu=name,memory.total --format=csv

SOURCES=(chartqa c2t_statista c2t_pew crbench)

CURRENT_SOURCE="${SOURCE:-${SOURCES[${SLURM_ARRAY_TASK_ID:-0}]}}"

LIMIT_ARGS=()

if [[ -n "${LIMIT:-}" ]]; then
    LIMIT_ARGS=(--limit "$LIMIT")
fi

/home/${USER}/.conda/envs/${QACR_ENV:-qacr}/bin/python -m qacr.encode.siglip2 \
    --source "$CURRENT_SOURCE" \
    --fields query desc table meta \
    --skip-excluded \
    "${LIMIT_ARGS[@]}" \
    --set paths.cache="/scratch/${USER}/siglip2-cache"