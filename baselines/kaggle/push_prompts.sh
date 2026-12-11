#!/bin/bash
# Copy the prompts of the given runs into the private Kaggle dataset as prompts_<run>_<split>.jsonl, publish a
# new dataset version, then remove the copies (VinAI licence: the prompts stay private).
# Usage: code/kaggle/push_prompts.sh "message" run [run ...]      e.g. ... "4 baselines" zeroshot dicl cot
set -e
cd "$(dirname "$0")/../.."        # VIR2/
MSG=$1; shift
D=code/kaggle/dataset
for run in "$@"; do
  for split in dev test; do
    cp Ket_Qua/prompts/$run/prompts_$split.jsonl $D/prompts_${run}_$split.jsonl
  done
done
ls -la $D
kaggle datasets version -p $D -m "$MSG"
rm -f $D/prompts_*.jsonl
