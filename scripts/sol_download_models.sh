#!/bin/bash
# Pre-download the models into /scratch so GPU jobs never wait on downloads.
# Run inside an interactive CPU session (salloc -p public -q class -t 0-3 -c 4):
#   bash scripts/sol_download_models.sh
#   MODELS=openai/clip-vit-large-patch14 bash scripts/sol_download_models.sh   # only the listed models
set -euo pipefail
source scripts/sol_env.sh
QWEN="${QWEN:-Qwen/Qwen2.5-VL-7B-Instruct}"
MODELS="${MODELS:-google/deplot BAAI/bge-base-en-v1.5 $QWEN openai/clip-vit-large-patch14}"
python - << PY
from huggingface_hub import snapshot_download
for repo in "$MODELS".split():
    print("downloading", repo)
    snapshot_download(repo, ignore_patterns=["*.h5", "*.msgpack", "*.onnx", "*.ot"])  # PyTorch weights only
print("done; cached under $HF_HOME")
PY
