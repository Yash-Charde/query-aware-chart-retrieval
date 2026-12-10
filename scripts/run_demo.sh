#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export TOKENIZERS_PARALLELISM=false

if [[ -n "${DEMO_PYTHON:-}" ]]; then
  demo_python="$DEMO_PYTHON"
elif python3 -c 'import numpy, torch' >/dev/null 2>&1; then
  demo_python=python3
elif command -v conda >/dev/null 2>&1 && \
     conda run -n d2l python -c 'import numpy, torch' >/dev/null 2>&1; then
  exec conda run --no-capture-output -n d2l python scripts/demo_server.py "$@"
else
  echo 'Activate a Python environment with the project dependencies or set DEMO_PYTHON.' >&2
  exit 1
fi

exec "$demo_python" scripts/demo_server.py "$@"
