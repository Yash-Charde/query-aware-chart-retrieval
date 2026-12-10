#!/usr/bin/env bash
set -euo pipefail

variant="${1:?usage: scripts/train_full_chartqa_crbench.sh smol|gemma [gate]}"
gate="${2:-query_gate}"
case "$variant" in
  smol|gemma) ;;
  *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac
case "$gate" in
  sem_only|table_only|fixed|global|query_gate|reliability_gate) ;;
  *) echo "unknown gate: $gate" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
train_python="${TRAIN_PYTHON:-python3}"
export PYTHONPATH=src:.pythondeps
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"

test -s data/processed/excluded_charts.txt || {
  echo "Run the CRBench-overlap screen before training: python -m qacr.data.dedup --set 'sources.train=[chartqa]'" >&2
  exit 1
}

run_name="${variant}_${gate}_all_chartqa"
"$train_python" -m qacr.train --set \
  'sources.train=[chartqa]' \
  "paths.cache=cache/variants/$variant" \
  'train.use_all_cached_splits=true' \
  "model.gate=$gate" \
  "train.run_name=$run_name" \
  'train.device=cpu'

# CRBench is evaluated only after training; its labels never select a checkpoint.
"$train_python" -m qacr.evaluate.run \
  --source crbench \
  --methods zs_desc zs_table zs_equal zs_meta \
  --checkpoints "runs/$run_name/best.pt" \
  --name "${run_name}_crbench"
