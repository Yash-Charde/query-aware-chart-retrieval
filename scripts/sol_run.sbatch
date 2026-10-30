#!/bin/bash
# Run any single command on one GPU, e.g.
#   sbatch scripts/sol_run.sbatch pytest -q
#   sbatch scripts/sol_run.sbatch python -m qacr.encode.bge --source chartqa
#   sbatch scripts/sol_run.sbatch make train-all
#   sbatch scripts/sol_run.sbatch python -m qacr.evaluate.run --checkpoints runs/*/best.pt
# Arguments after the script name are the command. Logs go to logs/qacr-run_<jobid>.out.
#SBATCH -J qacr-run
#SBATCH -p htc
#SBATCH -q public
#SBATCH -t 0-4
#SBATCH -G 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -o logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sol_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "+ $*"
"$@"
