#!/bin/bash



#SBATCH -J bge-crbench-q

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-1

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH -o logs/bge-crbench-q_%j.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"



mkdir -p logs



echo "===== CRBENCH BGE QUERIES ====="

echo "Job: $SLURM_JOB_ID"

echo "Started: $(date)"



$PYTHON scripts/encode_crbench_queries_bge.py



echo ""

echo "===== VERIFY ====="



$PYTHON - <<'PY'

import json

import numpy as np



x = np.load("cache/crbench/emb/bge_query.npy")



with open("cache/crbench/emb/bge_query.ids.json") as f:

    ids = json.load(f)



print("Embeddings:", x.shape, x.dtype)

print("IDs:", len(ids))



assert x.shape == (326, 768)

assert len(ids) == 326



print("CRBench BGE query cache OK")

PY



echo "Finished: $(date)"
