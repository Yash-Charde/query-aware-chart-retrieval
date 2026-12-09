#!/bin/bash
#SBATCH -J qacr-siglip2
#SBATCH -p public
#SBATCH -q class
#SBATCH -t 0-4
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -o logs/siglip2/%x_%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/sol_env.sh

export HF_HOME="/scratch/${USER}/hf-cache"

mkdir -p "$HF_HOME"
CACHE_ROOT="${CACHE_ROOT:-/scratch/${USER}/siglip2-large384-fusion-cache}"
mkdir -p "$CACHE_ROOT"
mkdir -p logs/siglip2

nvidia-smi --query-gpu=name,memory.total --format=csv

CURRENT_SOURCE="${SOURCE:-crbench}"

LIMIT_ARGS=()

if [[ -n "${LIMIT:-}" ]]; then
    LIMIT_ARGS=(--limit "$LIMIT")
fi

/home/${USER}/.conda/envs/${QACR_ENV:-qacr}/bin/python -m qacr.encode.siglip2 \
    --source "$CURRENT_SOURCE" \
    --fields query siglip2_image \
    --skip-excluded \
    "${LIMIT_ARGS[@]}" \
    --set \
    paths.cache="$CACHE_ROOT" \
    siglip2.model=google/siglip2-large-patch16-384 \
    siglip2.name=siglip2l \
    siglip2.batch_size=8