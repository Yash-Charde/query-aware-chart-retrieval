#!/bin/bash

#SBATCH -J clip-global
#SBATCH -p public
#SBATCH -q class
#SBATCH -t 0-8
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -o logs/clip-global_%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export HF_HOME="/scratch/$USER/hf_cache"

PYTHON="/home/$USER/.conda/envs/qacr/bin/python"

echo "======================================"
echo "CLIP + Gold Table: FIXED 50/50"
echo "======================================"
echo "Job: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Started: $(date)"

nvidia-smi --query-gpu=name,memory.total --format=csv

echo ""
echo "CONFIG CHECK"
echo ""

$PYTHON - <<'PY'
from qacr.config import load_config

c = load_config("configs/fixed.yaml", [])

print("gate =", c.model.gate)
print("run =", c.train.run_name)
print("semantic =", c.get("semantic_field"))
print("query =", c.get("query_embedding_field"))
print("table =", c.get("table_field"))
print("sources =", list(c.sources.train))
print("epochs =", c.train.epochs)
PY

echo ""
echo "STARTING FIXED 50/50 TRAINING"
echo ""


$PYTHON -m qacr.train --config configs/global.yaml

echo ""
echo "Finished: $(date)"
