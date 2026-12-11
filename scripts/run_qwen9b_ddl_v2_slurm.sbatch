#!/usr/bin/env bash
#SBATCH --job-name=dail_qwen9b_ddl_v2
#SBATCH --partition=ws
#SBATCH --nodelist=ws164
#SBATCH --gres=gpu:3090ti:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi/logs/slurm_qwen9b_ddl_v2_%j.log
#SBATCH --error=/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi/logs/slurm_qwen9b_ddl_v2_%j.log

set -euo pipefail

ROOT="/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi"
PY="$ROOT/.venv/bin/python"
VLLM_VENV="/data/work/phongnh/local/vllm_host/venv"
export HF_HOME="/data/work/phongnh/local/hf_cache"
export NLTK_DATA="$ROOT/nltk_data"
chmod -R go-w "$NLTK_DATA" 2>/dev/null || true
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$ROOT/logs" "$HF_HOME"

if [ -x "$VLLM_VENV/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin/nvcc" ]; then
    export CUDA_HOME="$VLLM_VENV/lib/python3.11/site-packages/nvidia/cuda_nvcc"
    export PATH="$CUDA_HOME/bin:$PATH"
fi

PORT=18003
echo "=== [$(date)] Host: $(hostname) | Job: $SLURM_JOB_ID | SchemaFormat: CREATE TABLE DDL ==="
nvidia-smi

echo "=== [$(date)] Starting vLLM Qwen/Qwen3.5-9B (base) on 127.0.0.1:${PORT} ==="
"$VLLM_VENV/bin/vllm" serve Qwen/Qwen3.5-9B \
    --served-model-name qwen3.5-9b \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 16 \
    --attention-backend FLASH_ATTN \
    --enforce-eager \
    --enable-prefix-caching \
    --seed 2026 \
    --host 127.0.0.1 \
    --port "$PORT" \
    > "$ROOT/logs/vllm_qwen9b_ddl_v2_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!

cleanup() {
    echo "=== [$(date)] Cleaning up vLLM PID $VLLM_PID ==="
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "=== [$(date)] vLLM Qwen3.5-9B READY after $((i*3))s ==="
        curl -s "http://127.0.0.1:${PORT}/v1/models"
        echo ""
        break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[ERROR] vLLM process exited unexpectedly!"
        tail -n 60 "$ROOT/logs/vllm_qwen9b_ddl_v2_${SLURM_JOB_ID}.log"
        exit 1
    fi
    sleep 3
done

if ! curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[ERROR] Timed out waiting for vLLM Qwen3.5-9B!"
    tail -n 60 "$ROOT/logs/vllm_qwen9b_ddl_v2_${SLURM_JOB_ID}.log"
    exit 1
fi

echo "=== [$(date)] Running V2 CREATE TABLE DDL P2 (BGE-M3 DAIL 5-shot only, Pre-SQL from mschema_v2 P1) on dev (954) & test (1,908) ==="
"$PY" "$ROOT/scripts/run_mschema_benchmark.py" \
    --vllm-url "http://127.0.0.1:${PORT}" \
    --model qwen3.5-9b \
    --embed-device cpu \
    --schema-format ddl \
    --pre-sql-dir "$ROOT/results/qwen3_5_9b_mschema_v2" \
    --splits dev,test \
    --modes P2_mschema_dail_5shot \
    --k-shot 5 \
    --workers 16 \
    --out-tag qwen3_5_9b_ddl_v2

echo "=== [$(date)] Compiling updated BENCHMARK_RESULTS.md ==="
"$PY" "$ROOT/scripts/compile_report.py"
touch "$ROOT/logs/QWEN9B_DDL_V2_DONE"
echo "=== [$(date)] FINISHED Qwen3.5-9B CREATE TABLE DDL V2 BENCHMARK! ==="
