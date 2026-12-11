#!/bin/bash
# Copy OmniSQL prompts of the given runs into the PRIVATE Kaggle dataset as prompts_<run>_<split>.jsonl,
# create it (first time, private) or publish a new version, then remove the copies (VinAI licence).
# Usage: [SPLITS="test msdev"] code/omnisql/kaggle/push_prompts.sh "message" run [run ...]   e.g. ... "greedy" omnisql_greedy
# A dataset version holds ONLY the files pushed with it; splits a run has no prompt file for are skipped.
set -e
cd "$(dirname "$0")/../../.."        # VIR2/
MSG=$1; shift
KAGGLE=${KAGGLE:-../.venv/bin/kaggle}
D=code/omnisql/kaggle/dataset
for run in "$@"; do
  for split in ${SPLITS:-dev test}; do
    [ -f Ket_Qua/prompts/$run/prompts_$split.jsonl ] || continue
    cp Ket_Qua/prompts/$run/prompts_$split.jsonl $D/prompts_${run}_$split.jsonl
  done
done
ls -la $D
if $KAGGLE datasets status kazutojourney/omnisql-vitext2sql-prompts >/dev/null 2>&1; then
  $KAGGLE datasets version -p $D -m "$MSG"
else
  $KAGGLE datasets create -p $D        # private unless --public
fi
rm -f $D/prompts_*.jsonl
