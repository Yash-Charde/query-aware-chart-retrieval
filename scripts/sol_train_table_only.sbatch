#!/bin/bash



#SBATCH -J clip-table-only

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-8

#SBATCH -G a100:1

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH -o logs/clip-table-only_%j.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



export HF_HOME="/scratch/ntaneja3/hf_cache"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"



echo "======================================"

echo "CLIP + Gold Table: TABLE ONLY"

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



cfg = load_config(

    "configs/default.yaml",

    [

        "model.gate=table_only",

        "train.epochs=10",

        "train.run_name=clip_gold_table_only",

        "train.hard_negatives.enabled=true",

    ],

)



print("semantic =", cfg.get("semantic_field"))

print("query =", cfg.get("query_embedding_field"))

print("table =", cfg.get("table_field"))

print("sources =", list(cfg.sources.train))

print("gate =", cfg.model.gate)

print("epochs =", cfg.train.epochs)

PY



echo ""

echo "STARTING TABLE-ONLY TRAINING"

echo ""



#$PYTHON -m qacr.train \

 #   --set \

  #  model.gate=table_only \

   # train.epochs=10 \

    #train.run_name=clip_gold_table_only \

    #train.hard_negatives.enabled=true
$PYTHON -m qacr.train --config configs/table_only.yaml



echo ""

echo "======================================"

echo "Finished: $(date)"

echo "======================================"
