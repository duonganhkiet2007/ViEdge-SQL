#!/bin/bash
# Score the MultiSpider-VI dev runs (split msdev, greedy) and rebuild Ket_Qua/BANG_MULTISPIDER.md.
# Responses are read from Ket_Qua/kaggle/<run>/responses_msdev.jsonl; system tag from the run prefix.
# Usage (from anywhere): code/omnisql/score_multispider.sh [run ...]
set -e
cd "$(dirname "$0")/../.."          # VIR2/
PY=../.venv/bin/python
RUNS=${@:-omnisql_ms_en_greedy omnisql_ms_viq_greedy qwencoder7b_ms_en_greedy qwencoder7b_ms_viq_greedy}
for run in $RUNS; do
  case $run in qwencoder7b_*) SYS=qwen25coder7b ;; omnisql_*) SYS=omnisql7b ;; *) echo "unknown prefix: $run"; exit 1 ;; esac
  $PY code/omnisql/omnisql_to_sql.py --run $run --split msdev
  $PY code/eval_ex_multispider.py --pred Ket_Qua/pred/$run/pred_msdev.sql --out Ket_Qua/eval/${run}_${SYS}_msdev 2>&1 \
    | grep -E '^ "(EX|ValidSQL)"' | tr -d '\n'; echo "  <- $run"
done
$PY code/multispider_table.py 2>&1 | grep -v -i warning
