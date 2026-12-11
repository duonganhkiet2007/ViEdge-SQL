#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi"
PY="$ROOT/.venv/bin/python"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
export HF_HOME="/data/work/phongnh/local/hf_cache"

echo "=== [$(date)] Waiting for vLLM on 127.0.0.1:18000 ==="
for i in $(seq 1 60); do
    if curl -sf http://127.0.0.1:18000/v1/models >/dev/null 2>&1; then
        echo "=== [$(date)] vLLM is READY! ==="
        break
    fi
    sleep 2
done
curl -sf http://127.0.0.1:18000/v1/models

echo "=== [$(date)] Step 1/3: Running Full Ablation (M0..M5) on ViText2SQL (dev + test) with Qwen3-4B-AWQ ==="
"$PY" "$ROOT/scripts/run_benchmark.py" \
    --backend vllm \
    --vllm-url http://127.0.0.1:18000 \
    --model qwen3-4b \
    --embed-device cuda \
    --splits dev,test \
    --modes M0_basic_0shot,M1_cr_0shot,M2_cr_sl_0shot,M3_cr_sl_vr_0shot,M4_dail_qmask_5shot,M5_dail_full_5shot \
    --k-shot 5 \
    --workers 16 \
    --out-tag qwen3_4b_base

echo "=== [$(date)] Selecting Best DAIL-SQL Mode from Qwen3-4B Dev Results ==="
BEST_MODE=$("$PY" -c "
import json
d = json.load(open('$ROOT/results/qwen3_4b_base/master_summary.json'))['dev']
best_m = max(d.keys(), key=lambda m: (d[m]['summary']['all']['EX'], d[m]['summary']['all']['EM']))
print(best_m)
")
echo "=== Best mode on dev: $BEST_MODE ==="

echo "=== [$(date)] Step 2/3: Running Gemini 3.1 Flash-Lite (10-key pool) with Best Mode ($BEST_MODE) on TEST (1,908) and DEV (954) ==="
"$PY" "$ROOT/scripts/run_benchmark.py" \
    --backend gemini \
    --model gemini-3.1-flash-lite-preview \
    --env-file /data/work/phongnh/local/SemEval/.env \
    --embed-device cuda \
    --splits test,dev \
    --modes "$BEST_MODE" \
    --k-shot 5 \
    --workers 8 \
    --pre-sql-dir "$ROOT/results/qwen3_4b_base" \
    --out-tag gemini_3_1_flash_lite || echo "[WARN] Gemini run stopped early (check quota log); partial splits saved."

echo "=== [$(date)] Step 3/3: Compiling Final Benchmark Report ==="
"$PY" "$ROOT/scripts/compile_report.py"

echo "=== [$(date)] Stopping vLLM tmux session to free local GPU ==="
tmux kill-session -t dail_vllm 2>/dev/null || true
touch "$LOG_DIR/PIPELINE_DONE"
echo "=== [$(date)] ALL BENCHMARK RUNS COMPLETED SUCCESSFULLY! ==="
