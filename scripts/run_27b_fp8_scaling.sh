#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi"
PY="$ROOT/.venv/bin/python"
EP="$ROOT/kaggle_run/endpoints_27b_fp8.json"
LOG_ALL="$ROOT/logs/run_27b_fp8_scaling.log"

mkdir -p "$ROOT/logs" "$ROOT/outputs" "$ROOT/results"

{
  echo "=== [1/2] START MultiSpider-Vi DEV (1034q) — Qwen3.5-27B-FP8 @ $(date) ==="
  "$PY" -u "$ROOT/scripts/run_multi_generator_v2.py" \
    --endpoints "$EP" \
    --data-dir "$ROOT/data/multispider_vi" \
    --split dev \
    --k-shot 3 \
    --workers 2 \
    --embed-device cuda \
    --out-tag qwen3_5_27b_fp8_multi_gen_v2_pot2_multispider \
    --jsonl-name generator_v2_pot2_27b_fp8_multispider_dev_candidates.jsonl

  echo "=== [1/2] DONE MultiSpider-Vi DEV @ $(date) ==="

  echo "=== [2/2] START ViText2SQL TEST (1908q) — Qwen3.5-27B-FP8 @ $(date) ==="
  "$PY" -u "$ROOT/scripts/run_multi_generator_v2.py" \
    --endpoints "$EP" \
    --data-dir "$ROOT/data/processed" \
    --split test \
    --k-shot 3 \
    --workers 2 \
    --embed-device cuda \
    --out-tag qwen3_5_27b_fp8_multi_gen_v2_pot2 \
    --jsonl-name generator_v2_pot2_27b_fp8_test_candidates.jsonl

  echo "=== [2/2] DONE ViText2SQL TEST @ $(date) ==="
  touch "$ROOT/logs/MULTI_GEN_V2_POT2_27B_FP8_ALL_DONE"
} >> "$LOG_ALL" 2>&1
