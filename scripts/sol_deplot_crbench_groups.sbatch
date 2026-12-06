#!/bin/bash



#SBATCH -J deplot-crbench

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-8

#SBATCH -G a100:1

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH --array=0-3%2

#SBATCH -o logs/deplot-crbench_%A_%a.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"

IDS_FILE="data/processed/crbench_group_ids.txt"



mkdir -p logs



echo "======================================"

echo "CRBench Controlled-Group DePlot"

echo "Job: $SLURM_JOB_ID"

echo "Shard: $SLURM_ARRAY_TASK_ID"

echo "Host: $(hostname)"

echo "Started: $(date)"

echo "======================================"



echo ""

echo "===== GPU ====="

nvidia-smi --query-gpu=name,memory.total --format=csv



$PYTHON - <<'PY'

import torch

print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():

    raise RuntimeError("CUDA unavailable")

print("GPU:", torch.cuda.get_device_name(0))

PY



echo ""

echo "===== INPUT ====="

echo "IDs file: $IDS_FILE"

echo "Controlled charts: $(wc -l < "$IDS_FILE")"



echo ""

echo "===== DEPLOT ====="



$PYTHON -m qacr.preprocess.deplot --config configs/clip_b16.yaml --source crbench --ids-file "$IDS_FILE" --shard "$SLURM_ARRAY_TASK_ID" --num-shards 4



echo ""

echo "===== SHARD COMPLETE ====="

echo "Finished: $(date)"
