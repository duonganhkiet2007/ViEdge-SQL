#!/bin/bash
# Pha 1: build prompts for dev and test. Usage: code/run_build_prompts.sh [method ...]
#   methods: vir2 (3 shards, slow: POS beam search), dicl, zeroshot, cot, random (seeds 1 2 3)
# Default: all of them. Run from anywhere.
set -e
cd "$(dirname "$0")/.."          # VIR2/
PY=../.venv/bin/python
mkdir -p Ket_Qua/logs
METHODS=${@:-"zeroshot cot random dicl vir2"}
for m in $METHODS; do
  for split in dev test; do
    case $m in
      vir2)
        for k in 0 1 2; do
          $PY code/build_prompts.py --method vir2 --split $split --shard $k --nshards 3 > Ket_Qua/logs/build_vir2_${split}_shard$k.out 2>&1 &
        done
        wait
        $PY code/build_prompts.py --method vir2 --split $split --merge --nshards 3 ;;
      random)
        for s in 1 2 3; do $PY code/build_prompts.py --method random --seed $s --split $split; done ;;
      *)
        $PY code/build_prompts.py --method $m --split $split ;;
    esac
  done
done
