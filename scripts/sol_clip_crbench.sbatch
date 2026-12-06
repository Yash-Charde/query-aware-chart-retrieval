#!/bin/bash



#SBATCH -J clip-crbench

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-4

#SBATCH -G a100:1

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH -o logs/clip-crbench_%j.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"



mkdir -p logs



echo "======================================"

echo "CRBench CLIP-B/16 Encoding"

echo "Job: $SLURM_JOB_ID"

echo "Host: $(hostname)"

echo "Started: $(date)"

echo "======================================"



nvidia-smi --query-gpu=name,memory.total --format=csv



$PYTHON - <<'PY'

import torch

print("CUDA:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

PY



#$PYTHON -m qacr.encode.clip \

#    --config configs/clip_b16.yaml \

 #   --source crbench \

  #  --mode all

$PYTHON -m qacr.encode.clip --config configs/clip_b16.yaml --source crbench --mode all

echo ""

echo "Finished: $(date)"
