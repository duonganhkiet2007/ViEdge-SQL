#!/bin/bash
# MAC-SQL, Pha 3: run.py outputs -> SQL, EX (default rules and --keep-distinct), value-error stats, then rebuild
# Ket_Qua/BANG_BASELINE.md. Eval folders: Ket_Qua/eval/macsql_qwen35_<split>[_keepdistinct].
# Usage: code/macsql/score_macsql.sh [results dir, default Ket_Qua/kaggle/macsql/macsql_out]
set -e
cd "$(dirname "$0")/../.."          # VIR2/
PY=../.venv/bin/python
RES=${1:-Ket_Qua/kaggle/macsql/macsql_out}
for split in dev test; do
  $PY code/macsql/macsql_to_sql.py --results $RES --split $split --run macsql
  $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/macsql/pred_$split.sql --out Ket_Qua/eval/macsql_qwen35_$split > /dev/null
  $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/macsql/pred_$split.sql --out Ket_Qua/eval/macsql_qwen35_${split}_keepdistinct --keep-distinct > /dev/null
  $PY code/analyze_value_errors.py --run macsql_qwen35_$split 2>&1 | grep -v -i warning | head -3
done
$PY code/make_table.py > /dev/null
echo "table: Ket_Qua/BANG_BASELINE.md"
