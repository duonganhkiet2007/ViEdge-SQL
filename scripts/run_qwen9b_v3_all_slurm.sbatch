#!/usr/bin/env bash
#SBATCH --job-name=dail_qwen9b_v3_all
#SBATCH --partition=ws
#SBATCH --nodelist=ws164
#SBATCH --gres=gpu:3090ti:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi/logs/slurm_qwen9b_v3_all_%j.log
#SBATCH --error=/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi/logs/slurm_qwen9b_v3_all_%j.log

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

PORT=18004
echo "=== [$(date)] Host: $(hostname) | Job: $SLURM_JOB_ID | V3 M-Schema (ViText2SQL + MultiSpider 1.0 Vi) ==="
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
    > "$ROOT/logs/vllm_qwen9b_v3_all_${SLURM_JOB_ID}.log" 2>&1 &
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
        tail -n 60 "$ROOT/logs/vllm_qwen9b_v3_all_${SLURM_JOB_ID}.log"
        exit 1
    fi
    sleep 3
done

if ! curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[ERROR] Timed out waiting for vLLM Qwen3.5-9B!"
    tail -n 60 "$ROOT/logs/vllm_qwen9b_v3_all_${SLURM_JOB_ID}.log"
    exit 1
fi

echo "=== [$(date)] PART 1: ViText2SQL V3 M-Schema (5-shot only, Pre-SQL from mschema_v2 P1) on dev (954) & test (1,908) ==="
"$PY" "$ROOT/scripts/run_mschema_benchmark.py" \
    --vllm-url "http://127.0.0.1:${PORT}" \
    --model qwen3.5-9b \
    --embed-device cpu \
    --index-subdir bge_m3_indices_v3 \
    --v3-mode \
    --schema-format mschema \
    --pre-sql-dir "$ROOT/results/qwen3_5_9b_mschema_v2" \
    --splits dev,test \
    --modes P2_mschema_dail_5shot \
    --k-shot 5 \
    --workers 16 \
    --out-tag qwen3_5_9b_mschema_v3

echo "=== [$(date)] PART 2: MultiSpider 1.0 Vi (with_english_value) V3 M-Schema (P1 0-shot + P2 5-shot) on dev (1,034) ==="
"$PY" "$ROOT/scripts/run_mschema_benchmark.py" \
    --vllm-url "http://127.0.0.1:${PORT}" \
    --model qwen3.5-9b \
    --embed-device cpu \
    --data-dir "$ROOT/data/multispider_vi" \
    --index-subdir bge_m3_indices_v3 \
    --v3-mode \
    --schema-format mschema \
    --splits dev \
    --modes P1_mschema_0shot,P2_mschema_dail_5shot \
    --k-shot 5 \
    --workers 16 \
    --out-tag qwen3_5_9b_multispider_vi_v3

echo "=== [$(date)] Compiling updated BENCHMARK_RESULTS.md ==="
"$PY" "$ROOT/scripts/compile_report.py"
touch "$ROOT/logs/QWEN9B_V3_ALL_DONE"
echo "=== [$(date)] FINISHED Qwen3.5-9B V3 (ViText2SQL + MultiSpider 1.0 Vi)! ==="
