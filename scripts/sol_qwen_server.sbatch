#!/bin/bash
# Fast Qwen descriptions: start a vLLM server from Sol's shared Apptainer image (the way
# docs.rc.asu.edu/vllm prescribes: no pip-installed vLLM), then send this shard's charts to it.
#   mkdir -p logs
#   sbatch --export=ALL,SOURCE=chartqa scripts/sol_qwen_server.sbatch
#   QACR_ARGS="--limit 200" sbatch --export=ALL,SOURCE=chartqa --array=0 scripts/sol_qwen_server.sbatch   # timing test
#   sbatch --export=ALL,SOURCE=crbench,PROMPT=metadata --array=0-1%2 scripts/sol_qwen_server.sbatch      # metadata baseline
# Course-account defaults as in sol_gpu_job.sbatch (2 running jobs, 8 h each, <= 10 queued).
#SBATCH -J qacr-qwen
#SBATCH -p public
#SBATCH -q class
#SBATCH -t 0-8
#SBATCH -G a100:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --array=0-3%2
#SBATCH -o logs/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sol_env.sh                       # client env + HF_HOME in scratch
export PYTORCH_ALLOC_CONF=expandable_segments:True

# Shared image named in the Sol vLLM docs; override with VLLM_SIF if RC updates it.
SIF="${VLLM_SIF:-/packages/apps/simg/vllm-cu129-nightly-0426.sif}"
[ -f "$SIF" ] || { echo "vLLM image $SIF not found; check docs.rc.asu.edu/vllm and set VLLM_SIF"; exit 1; }
MODEL="${QWEN_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
PORT=$(shuf -i 8000-9000 -n 1)
SERVER_LOG="logs/vllm_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.log"

# "apptainer exec" passes arguments through unchanged. ("apptainer run" goes through the
# image's runscript, which strips the quotes from JSON options like {"image":1}.)
if apptainer exec "$SIF" which vllm > /dev/null 2>&1; then
  SERVE=(vllm serve "$MODEL")
else  # older images without the vllm command-line tool
  SERVE=(python3 -m vllm.entrypoints.openai.api_server --model "$MODEL")
fi
apptainer exec --nv \
  --bind /scratch \
  --env PYTORCH_ALLOC_CONF=$PYTORCH_ALLOC_CONF \
  --env HF_HOME=$HF_HOME \
  "$SIF" \
  "${SERVE[@]}" \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"image":1}' \
  --mm-processor-kwargs '{"max_pixels":1003520}' \
  --gpu-memory-utilization 0.90 \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on port $PORT (log: $SERVER_LOG)"
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; then echo "server ready after $((i * 10)) s"; break; fi
  if ! kill -0 $SERVER_PID 2>/dev/null; then echo "vLLM exited early:"; tail -40 "$SERVER_LOG"; exit 1; fi
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "server not ready after 30 min"; tail -40 "$SERVER_LOG"; exit 1; }

SKIP=()
[ -f data/processed/excluded_charts.txt ] && SKIP=(--skip-excluded)
python -m qacr.preprocess.qwen_describe --source "${SOURCE:?set SOURCE}" --prompt "${PROMPT:-describe}" "${SKIP[@]}" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}" \
  --set qwen.backend=server "qwen.server_url=http://127.0.0.1:$PORT/v1" "qwen.server_model=$MODEL" qwen.concurrency=32 \
  ${QACR_ARGS:-}
