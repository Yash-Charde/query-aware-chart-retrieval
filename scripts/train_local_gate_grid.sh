#!/usr/bin/env bash
set -euo pipefail

variant="${1:?usage: scripts/train_local_gate_grid.sh smol|gemma}"
case "$variant" in
  smol|gemma) ;;
  *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
for gate in sem_only table_only fixed global query_gate reliability_gate; do
  bash scripts/train_full_chartqa_crbench.sh "$variant" "$gate"
done
