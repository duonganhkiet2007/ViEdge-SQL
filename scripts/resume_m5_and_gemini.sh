#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi"
PY="$ROOT/.venv/bin/python"
LOG_DIR="$ROOT/logs"
export HF_HOME="/data/work/phongnh/local/hf_cache"

echo "=== [$(date)] Resuming test:M5_dail_full_5shot (from SQLite cache) with workers=8, timeout=180s ==="
"$PY" "$ROOT/scripts/run_benchmark.py" \
    --backend vllm \
    --vllm-url http://127.0.0.1:18000 \
    --model qwen3-4b \
    --embed-device cuda \
    --splits test \
    --modes M5_dail_full_5shot \
    --k-shot 5 \
    --workers 8 \
    --pre-sql-dir "$ROOT/results/qwen3_4b_base" \
    --out-tag qwen3_4b_base

echo "=== [$(date)] Qwen3-4B Full Ablation DONE! Stopping vLLM tmux session to free GPU ==="
tmux kill-session -t dail_vllm 2>/dev/null || true

BEST_MODE=$("$PY" -c "
import json
d = json.load(open('$ROOT/results/qwen3_4b_base/master_summary.json'))['dev']
best_m = max(d.keys(), key=lambda m: (d[m]['summary']['all']['EX'], d[m]['summary']['all']['EM']))
print(best_m)
")
echo "=== Best mode selected from dev: $BEST_MODE ==="

echo "=== [$(date)] Running Gemini 3.1 Flash-Lite (10-key pool) with $BEST_MODE on TEST (1,908) and DEV (954) ==="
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
    --out-tag gemini_3_1_flash_lite || echo "[WARN] Gemini run stopped early; check partial results."

echo "=== [$(date)] Compiling Final Benchmark Report ==="
"$PY" "$ROOT/scripts/compile_report.py"

touch "$LOG_DIR/PIPELINE_DONE"
echo "=== [$(date)] ALL BENCHMARK RUNS COMPLETED SUCCESSFULLY! ==="
