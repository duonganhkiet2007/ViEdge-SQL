#!/bin/bash
# Score the "how much does the score move" runs (test only, greedy) and rebuild Ket_Qua/BANG_DO_THAY_DOI.md.
#   omnisql_en_greedy            -> code/eval_ex_en.py (English questions, Spider English databases)
#   omnisql_{nodau,viettat,golo}_greedy -> code/eval_ex.py (noisy Vietnamese questions, vi_database)
# Responses are read from Ket_Qua/kaggle/<run>/responses_test.jsonl.
# Usage (from anywhere): [SYS=qwen25coder7b] code/omnisql/score_shift.sh [run ...]
#   SYS = eval tag of the model (omnisql7b default; qwen25coder7b for the qwencoder7b_* runs)
set -e
cd "$(dirname "$0")/../.."          # VIR2/
PY=../.venv/bin/python
SYS=${SYS:-omnisql7b}
RUNS=${@:-omnisql_en_greedy omnisql_viq_en_greedy omnisql_nodau_greedy omnisql_viettat_greedy omnisql_golo_greedy}
for run in $RUNS; do
  $PY code/omnisql/omnisql_to_sql.py --run $run --split test
  if [[ $run == *_en_* ]]; then EV=code/eval_ex_en.py; else EV=code/eval_ex.py; fi
  $PY $EV --split test --pred Ket_Qua/pred/$run/pred_test.sql --out Ket_Qua/eval/${run}_${SYS}_test 2>&1 \
    | grep -E '"(EX|ValidSQL|n_scored)"' | tr -d '\n'; echo "  <- $run"
done
$PY code/shift_table.py --system $SYS 2>&1 | grep -v -i warning
