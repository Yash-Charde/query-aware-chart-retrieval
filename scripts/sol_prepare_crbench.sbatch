#!/bin/bash



#SBATCH -J crbench-prep

#SBATCH -p public

#SBATCH -q class

#SBATCH -t 0-2

#SBATCH -c 8

#SBATCH --mem=64G

#SBATCH -o logs/crbench-prep_%j.out



set -euo pipefail



cd "$SLURM_SUBMIT_DIR"



PYTHON="/home/ntaneja3/.conda/envs/qacr/bin/python"



mkdir -p logs



echo "======================================"

echo "CRBench preparation"

echo "Job: $SLURM_JOB_ID"

echo "Host: $(hostname)"

echo "Started: $(date)"

echo "======================================"



$PYTHON -m qacr.data.prepare --source crbench



echo ""

echo "Processed files:"

ls -lh data/processed/crbench



echo ""

echo "Line counts:"

wc -l data/processed/crbench/*.jsonl



echo ""

echo "Finished: $(date)"
