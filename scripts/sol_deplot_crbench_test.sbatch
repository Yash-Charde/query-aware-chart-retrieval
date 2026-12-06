#!/bin/bash



#SBATCH -J deplot-test

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-1

#SBATCH -G a100:1

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH -o logs/deplot-test_%j.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"



mkdir -p logs



echo "======================================"

echo "CRBench DePlot 2-Chart Test"

echo "======================================"

echo "Job ID: $SLURM_JOB_ID"

echo "Host: $(hostname)"

echo "Started: $(date)"

echo ""



echo "===== GPU INFORMATION ====="

nvidia-smi



echo ""

echo "===== CUDA CHECK ====="



$PYTHON - <<'PY'

import torch



print("PyTorch version:", torch.__version__)

print("CUDA available:", torch.cuda.is_available())



if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    print("CUDA version:", torch.version.cuda)

else:

    raise RuntimeError("CUDA is not available inside this Slurm job")

PY



echo ""

echo "===== TEST IDS ====="



IDS_FILE="data/processed/crbench_test_ids.txt"



if [ ! -f "$IDS_FILE" ]; then

    echo "ERROR: $IDS_FILE does not exist."

    echo "Create it with:"

    echo "head -2 data/processed/crbench_group_ids.txt > $IDS_FILE"

    exit 1

fi



echo "IDs file: $IDS_FILE"

echo "Number of IDs: $(wc -l < "$IDS_FILE")"

cat "$IDS_FILE"



echo ""

echo "===== REMOVE OLD TEST OUTPUT IF NEEDED ====="

echo "Existing DePlot cache entries will normally be skipped."

echo "Output file: cache/crbench/deplot.shard0.jsonl"



echo ""

echo "===== STARTING DEPLOT ====="



$PYTHON -m qacr.preprocess.deplot --config configs/clip_b16.yaml --source crbench --ids-file "$IDS_FILE" --shard 0 --num-shards 1



echo ""

echo "===== DEPLOT FINISHED ====="



if [ -f cache/crbench/deplot.shard0.jsonl ]; then

    echo "Output file:"

    ls -lh cache/crbench/deplot.shard0.jsonl



    echo ""

    echo "Total cached rows:"

    wc -l cache/crbench/deplot.shard0.jsonl



    echo ""

    echo "Last two rows:"

    tail -2 cache/crbench/deplot.shard0.jsonl

else

    echo "ERROR: cache/crbench/deplot.shard0.jsonl was not created."

    exit 1

fi



echo ""

echo "======================================"

echo "Finished: $(date)"

echo "======================================"
