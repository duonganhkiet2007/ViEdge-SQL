#!/bin/bash
# Self-consistency run (e.g. cot_sc7), Pha 3: vote by execution result, EX of the voted SQL (default rules and
# --keep-distinct), value-error stats, EX of every single sample, pass@N, then rebuild Ket_Qua/BANG_BASELINE.md.
# Usage: code/score_sc.sh cot_sc7            (responses must be in Ket_Qua/kaggle/<run>/)
set -e
cd "$(dirname "$0")/.."          # VIR2/
PY=../.venv/bin/python
run=$1
for split in dev test; do
  $PY code/vote_sc.py --run $run --split $split 2>&1 | grep -v -i warning
  $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/$run/pred_$split.sql --out Ket_Qua/eval/${run}_qwen35_$split > /dev/null
  $PY code/eval_ex.py --split $split --pred Ket_Qua/pred/$run/pred_$split.sql --out Ket_Qua/eval/${run}_qwen35_${split}_keepdistinct --keep-distinct > /dev/null
  $PY code/analyze_value_errors.py --run ${run}_qwen35_$split 2>&1 | grep -v -i warning | head -3
  for f in Ket_Qua/pred/$run/samples/pred_${split}_s*.sql; do
    k=$(basename $f .sql | sed 's/.*_s//')
    $PY code/eval_ex.py --split $split --pred $f --out Ket_Qua/eval/${run}_samples/${split}_s$k > /dev/null
  done
  $PY - "$run" "$split" <<'PY'
import csv, glob, statistics, sys
run, split = sys.argv[1:]
per = [{r["i"]: r["match"] == "True" for r in csv.DictReader(open(f, encoding="utf-8")) if r["counted"] == "True"}
       for f in sorted(glob.glob(f"Ket_Qua/eval/{run}_samples/{split}_s*/per_question.csv"))]
ids = list(per[0])
ex = [100 * sum(p[i] for i in ids) / len(ids) for p in per]
print(f"  {run} {split}: single-sample EX {statistics.mean(ex):.2f} ± {statistics.stdev(ex):.2f} "
      f"(min {min(ex):.2f}, max {max(ex):.2f}); pass@{len(per)} {100 * sum(any(p[i] for p in per) for i in ids) / len(ids):.2f}")
PY
done
$PY code/make_table.py > /dev/null
echo "table: Ket_Qua/BANG_BASELINE.md"
