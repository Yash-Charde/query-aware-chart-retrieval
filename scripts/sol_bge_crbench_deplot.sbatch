#!/bin/bash



#SBATCH -J bge-deplot

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-1

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH -o logs/bge-deplot_%j.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"



mkdir -p logs



echo "======================================"

echo "CRBench DePlot -> BGE Encoding"

echo "======================================"

echo "Job: $SLURM_JOB_ID"

echo "Host: $(hostname)"

echo "Started: $(date)"

echo ""



echo "===== MEMORY ====="

free -h



echo ""

echo "===== ENCODING ====="



$PYTHON scripts/encode_crbench_deplot_bge.py



echo ""

echo "===== VERIFY ====="



$PYTHON - <<'PY'

import json

import numpy as np



x = np.load("cache/crbench/emb/deplot_table.npy")



with open("cache/crbench/emb/deplot_table.ids.json") as f:

    ids = json.load(f)



print("Embeddings:", x.shape, x.dtype)

print("IDs:", len(ids))

print("Unique IDs:", len(set(ids)))



assert x.shape == (688, 768)

assert len(ids) == 688

assert len(set(ids)) == 688



print("CRBench DePlot BGE cache OK")

PY



echo ""

echo "Finished: $(date)"
