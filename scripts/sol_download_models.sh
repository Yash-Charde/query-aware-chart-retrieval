#!/bin/bash
# Pre-download the three models into /scratch so GPU jobs never wait on downloads.
# Run inside a lightwork session:  bash scripts/sol_download_models.sh
set -euo pipefail
source scripts/sol_env.sh
QWEN="${QWEN:-Qwen/Qwen2.5-VL-7B-Instruct}"
python - << PY
from huggingface_hub import snapshot_download
for repo in ["google/deplot", "BAAI/bge-base-en-v1.5", "$QWEN"]:
    print("downloading", repo)
    snapshot_download(repo)
print("done; cached under $HF_HOME")
PY
