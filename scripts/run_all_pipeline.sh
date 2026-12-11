#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi"
PY="$ROOT/.venv/bin/python"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
rm -f "$LOG_DIR/PIPELINE_DONE" "$LOG_DIR/PIPELINE_FAILED"

export HF_HOME="/data/work/phongnh/local/hf_cache"

echo "=== [1/5] Waiting for local vLLM (qwen3-4b) on http://127.0.0.1:18000 ==="
for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:18000/v1/models >/dev/null 2>&1; then
        echo "[OK] vLLM is ready after $((i*2))s!"
        curl -s http://127.0.0.1:18000/v1/models
        echo ""
        break
    fi
    if ! tmux has-session -t dail_vllm 2>/dev/null; then
        echo "[ERROR] dail_vllm tmux session exited unexpectedly!"
        tail -n 40 "$LOG_DIR/vllm_qwen4b.log"
        touch "$LOG_DIR/PIPELINE_FAILED"
        exit 1
    fi
    sleep 2
done

if ! curl -sf http://127.0.0.1:18000/v1/models >/dev/null 2>&1; then
    echo "[ERROR] Timed out waiting for vLLM on port 18000"
    tail -n 40 "$LOG_DIR/vllm_qwen4b.log"
    touch "$LOG_DIR/PIPELINE_FAILED"
    exit 1
fi

echo "=== [2/5] Running 5-question smoke test (also builds train_dail_index.pkl) ==="
"$PY" "$ROOT/scripts/run_benchmark.py" \
    --backend vllm \
    --vllm-url http://127.0.0.1:18000 \
    --model qwen3-4b \
    --splits dev \
    --modes M0_basic_0shot,M4_dail_qmask_5shot,M5_dail_full_5shot \
    --limit 5 \
    --workers 5 \
    --out-tag _smoke_test
rm -rf "$ROOT/results/_smoke_test"

echo "=== [3/5] Running FULL Qwen3-4B-AWQ Ablation (M0..M5) on ViText2SQL DEV (954) & TEST (1,908) ==="
"$PY" "$ROOT/scripts/run_benchmark.py" \
    --backend vllm \
    --vllm-url http://127.0.0.1:18000 \
    --model qwen3-4b \
    --splits dev,test \
    --modes M0_basic_0shot,M1_cr_0shot,M2_cr_sl_0shot,M3_cr_sl_vr_0shot,M4_dail_qmask_5shot,M5_dail_full_5shot \
    --workers 16 \
    --out-tag qwen3_4b_base

echo "=== Stopping local vLLM daemon to free RTX 2080 Ti GPU ==="
tmux kill-session -t dail_vllm 2>/dev/null || true

BEST_MODE=$("$PY" -c "
import json
d = json.load(open('$ROOT/results/qwen3_4b_base/master_summary.json'))['dev']
best = max(d.keys(), key=lambda m: (d[m]['summary']['all']['EX'] + d[m]['summary']['all']['EM']))
print(best)
")
echo "=== [4/5] Best DAIL-SQL mode on Dev: ${BEST_MODE}. Running Gemini 3.1 Flash-Lite (10 keys) on TEST (1,908) & DEV (954) ==="

# Run TEST (1,908) first so primary benchmark split is guaranteed before any daily RPD limit
"$PY" "$ROOT/scripts/run_benchmark.py" \
    --backend gemini \
    --model gemini-3.1-flash-lite-preview \
    --env-file /data/work/phongnh/local/SemEval/.env \
    --splits test \
    --modes "$BEST_MODE" \
    --pre-sql-dir "$ROOT/results/qwen3_4b_base" \
    --workers 6 \
    --out-tag gemini_3_1_flash_lite || echo "[WARN] Gemini test run stopped early (check quota)."

# Also run DEV (954) if keys still have quota
"$PY" "$ROOT/scripts/run_benchmark.py" \
    --backend gemini \
    --model gemini-3.1-flash-lite-preview \
    --env-file /data/work/phongnh/local/SemEval/.env \
    --splits dev \
    --modes "$BEST_MODE" \
    --pre-sql-dir "$ROOT/results/qwen3_4b_base" \
    --workers 6 \
    --out-tag gemini_3_1_flash_lite || echo "[WARN] Gemini dev run stopped early (check quota)."

echo "=== [5/5] Compiling Final Benchmark Report ==="
"$PY" "$ROOT/scripts/compile_report.py"
touch "$LOG_DIR/PIPELINE_DONE"
echo "=== ALL BENCHMARKS COMPLETED SUCCESSFULLY ==="
