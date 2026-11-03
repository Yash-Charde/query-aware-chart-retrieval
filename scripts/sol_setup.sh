#!/bin/bash
# One-time setup on Sol. Run inside an interactive CPU session (not on the login node):
#   salloc -p public -q class -t 0-3 -c 4        # research accounts: -p lightwork -q public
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

# The fast Qwen path uses Sol's shared vLLM container (scripts/sol_qwen_server.sbatch),
# so vLLM is never pip-installed here, as docs.rc.asu.edu/vllm requires.

mkdir -p "/scratch/$USER/hf_cache" logs
echo
echo "Environment ready. Next: run the tests with  pytest -q"
