#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

export HF_HOME="/data/work/phongnh/local/hf_cache"
mkdir -p "$HF_HOME"

VLLM_BIN="/data/work/phongnh/local/vllm_docker_venv/bin/vllm"
PORT="${PORT:-18000}"
MODEL="${MODEL:-Qwen/Qwen3-4B-AWQ}"
SERVED_NAME="${SERVED_NAME:-qwen3-4b}"

if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[INFO] vLLM already listening on port ${PORT}"
    exit 0
fi

echo "[INFO] Launching vLLM (${MODEL} as ${SERVED_NAME}) on 127.0.0.1:${PORT} ..."
nohup "$VLLM_BIN" serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --dtype half \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80 \
    --max-num-seqs 16 \
    --enforce-eager \
    --seed 2026 \
    --host 127.0.0.1 \
    --port "$PORT" \
    > "$LOG_DIR/vllm_qwen4b.log" 2>&1 < /dev/null &

echo $! > "$LOG_DIR/vllm_qwen4b.pid"
echo "[INFO] Started vLLM PID $(cat "$LOG_DIR/vllm_qwen4b.pid"). Waiting for health check..."
