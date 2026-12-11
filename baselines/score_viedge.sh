#!/bin/bash
# Team method (ViEdge-SQL) rescored with this repo's scorer: rename to vi_database names, EX (default and
# --keep-distinct), value-error stats, table. Usage: code/score_viedge.sh
set -e
cd "$(dirname "$0")/.."          # VIR2/
PY=../.venv/bin/python
$PY code/rescore_viedge.py
for run in viedge_maj7 viedge_dc_greedy; do
  for split in dev test; do
    $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/$run/pred_$split.sql --out Ket_Qua/eval/${run}_qwen35_$split > /dev/null
    $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/$run/pred_$split.sql --out Ket_Qua/eval/${run}_qwen35_${split}_keepdistinct --keep-distinct > /dev/null
    $PY code/analyze_value_errors.py --run ${run}_qwen35_$split 2>&1 | grep -v -i warning | head -3
  done
done
$PY code/make_table.py > /dev/null
echo "table: Ket_Qua/BANG_BASELINE.md"
