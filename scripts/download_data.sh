#!/usr/bin/env bash
# Download the three datasets into data/raw/. Safe to re-run.
set -euo pipefail
mkdir -p data/raw
cd data/raw

# ChartQA: questions, chart images and gold tables (folder "ChartQA Dataset").
[ -d ChartQA ] || git clone --depth 1 https://github.com/vis-nlp/ChartQA.git

# Chart-to-Text: Statista and Pew charts with captions, titles and data tables.
[ -d Chart-to-text ] || git clone --depth 1 https://github.com/vis-nlp/Chart-to-text.git

# CRBench (evaluation only), linked from github.com/Evanwu1125/CRBench.
python - << 'PY'
from huggingface_hub import snapshot_download
snapshot_download("lutaoyan/CRBench", repo_type="dataset", local_dir="CRBench")
PY

echo "Done. Check CRBench with: python -m qacr.data.crbench --inspect"
