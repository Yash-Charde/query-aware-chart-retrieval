#!/bin/bash
# One-time setup on Sol. Run inside a lightwork session (not on the login node):
#   salloc -p lightwork -q public -t 0-4 -c 4
#   bash scripts/sol_setup.sh            # if CUDA does not work later: TORCH_CUDA=cu124 bash scripts/sol_setup.sh
set -euo pipefail
module load mamba/latest
TORCH_CUDA="${TORCH_CUDA:-cu126}"

if ! mamba env list | grep -qE "^qacr\s"; then
  mamba create -y -n qacr -c conda-forge python=3.11
fi
source activate qacr

# pip only ever runs inside the activated env, as Sol's docs require.
pip install --upgrade pip
pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
pip install -e ".[models,dev]"

# Optional fast Qwen backend in its own env (vLLM pins its own torch version):
#   VLLM=1 bash scripts/sol_setup.sh   then submit jobs with --export=ALL,QACR_ENV=qacr-vllm
if [ "${VLLM:-0}" = "1" ]; then
  mamba env list | grep -qE "^qacr-vllm\s" || mamba create -y -n qacr-vllm -c conda-forge python=3.11
  source activate qacr-vllm
  pip install vllm
  pip install -e ".[models,dev]"
fi

mkdir -p "/scratch/$USER/hf_cache" logs
echo
echo "Environment ready. Next: run the tests with  pytest -q"
