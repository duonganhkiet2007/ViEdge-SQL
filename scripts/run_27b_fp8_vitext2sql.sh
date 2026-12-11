#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/work/phongnh/local/TextToSQL-Vi/dail_sql_vi"
PY="$ROOT/.venv/bin/python"
EP="$ROOT/kaggle_run/endpoints_27b_fp8.json"
LOG_ALL="$ROOT/logs/run_27b_fp8_vitext2sql.log"

mkdir -p "$ROOT/logs" "$ROOT/outputs" "$ROOT/results"

{
  echo "=== [1/3] START ViText2SQL DEV (954q) — Qwen3.5-27B-FP8 (think_max=2560) @ $(date) ==="
  "$PY" -u "$ROOT/scripts/run_multi_generator_v2.py" \
    --endpoints "$EP" \
    --data-dir "$ROOT/data/processed" \
    --split dev \
    --k-shot 3 \
    --workers 2 \
    --think-max-tokens 2560 \
    --embed-device cuda \
    --out-tag qwen3_5_27b_fp8_multi_gen_v2_pot2 \
    --jsonl-name generator_v2_pot2_27b_fp8_dev_candidates.jsonl

  echo "=== [1/3] DONE ViText2SQL DEV @ $(date) ==="

  echo "=== [2/3] START ViText2SQL TEST (1908q) — Qwen3.5-27B-FP8 (think_max=2560) @ $(date) ==="
  "$PY" -u "$ROOT/scripts/run_multi_generator_v2.py" \
    --endpoints "$EP" \
    --data-dir "$ROOT/data/processed" \
    --split test \
    --k-shot 3 \
    --workers 2 \
    --think-max-tokens 2560 \
    --embed-device cuda \
    --out-tag qwen3_5_27b_fp8_multi_gen_v2_pot2 \
    --jsonl-name generator_v2_pot2_27b_fp8_test_candidates.jsonl

  echo "=== [2/3] DONE ViText2SQL TEST @ $(date) ==="

  echo "=== [3/3] RESUME MultiSpider-Vi DEV (1034q) — Qwen3.5-27B-FP8 (think_max=2560) @ $(date) ==="
  "$PY" -u "$ROOT/scripts/run_multi_generator_v2.py" \
    --endpoints "$EP" \
    --data-dir "$ROOT/data/multispider_vi" \
    --split dev \
    --k-shot 3 \
    --workers 2 \
    --think-max-tokens 2560 \
    --embed-device cuda \
    --out-tag qwen3_5_27b_fp8_multi_gen_v2_pot2_multispider \
    --jsonl-name generator_v2_pot2_27b_fp8_multispider_dev_candidates.jsonl

  echo "=== [3/3] DONE MultiSpider-Vi DEV @ $(date) ==="
  touch "$ROOT/logs/MULTI_GEN_V2_POT2_27B_FP8_ALL3_DONE"
} >> "$LOG_ALL" 2>&1
