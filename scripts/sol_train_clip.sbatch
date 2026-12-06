#!/bin/bash



#SBATCH -J clip-gold-train

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-8

#SBATCH -G a100:1

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH -o logs/clip-gold-train_%j.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



export HF_HOME="/scratch/ntaneja3/hf_cache"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"



echo "======================================"

echo "CLIP + Gold Table Multi-Dataset Training"

echo "======================================"

echo "Host: $(hostname)"

echo "Job: $SLURM_JOB_ID"

echo "Started: $(date)"



nvidia-smi --query-gpu=name,memory.total --format=csv



echo ""

echo "Checking configuration..."



$PYTHON - <<'PY'

from qacr.config import load_config



cfg = load_config(

    "configs/default.yaml",

    [

        "semantic_field=clip_image",

        "query_embedding_field=clip_query",

        "table_field=gold_table",

        "train.epochs=10",

        "train.run_name=clip_gold_multi_final",

        "train.hard_negatives.enabled=true",

    ],

)



print("semantic_field:", cfg.get("semantic_field"))

print("query_embedding_field:", cfg.get("query_embedding_field"))

print("table_field:", cfg.get("table_field"))

print("epochs:", cfg.train.epochs)

print("run_name:", cfg.train.run_name)

print("hard negatives:", cfg.train.hard_negatives.enabled)

print("training sources:", list(cfg.sources.train))

PY



echo ""

echo "Starting training..."

echo ""



$PYTHON -m qacr.train \

    --set \

    semantic_field=clip_image \

    query_embedding_field=clip_query \

    table_field=gold_table \

    train.epochs=10 \

    train.run_name=clip_gold_multi_final \

    train.hard_negatives.enabled=true



echo ""

echo "======================================"

echo "Finished: $(date)"

echo "======================================"
