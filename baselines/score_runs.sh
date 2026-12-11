#!/bin/bash
# Pha 3 for the given runs: responses -> SQL, EX (default rules and --keep-distinct), value-error stats, table.
# Usage: code/score_runs.sh run [run ...]      (responses must be in Ket_Qua/kaggle/<run>/)
set -e
cd "$(dirname "$0")/.."          # VIR2/
PY=../.venv/bin/python
for run in "$@"; do
  for split in dev test; do
    $PY code/responses_to_sql.py --run $run --split $split 2>&1 | grep -v -i warning
    $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/$run/pred_$split.sql --out Ket_Qua/eval/${run}_qwen35_$split > /dev/null
    $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/$run/pred_$split.sql --out Ket_Qua/eval/${run}_qwen35_${split}_keepdistinct --keep-distinct > /dev/null
    $PY code/analyze_value_errors.py --run ${run}_qwen35_$split 2>&1 | grep -v -i warning | head -3
  done
done
$PY code/make_table.py > /dev/null
echo "table: Ket_Qua/BANG_BASELINE.md"
