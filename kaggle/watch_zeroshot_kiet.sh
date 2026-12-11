#!/bin/bash
# Wait for kazutojourney/viedge-zeroshot-qwen35, download its output, score it (scripts/score_zeroshot.py).
T=$1
B=/data/work/kietda/local/NCKH/bird_viedge
while true; do
  s=$($B/kaggle/push_zeroshot_kiet.sh $T status 2>&1 | tail -1)
  case "$s" in *RUNNING*|*QUEUED*) sleep 180; continue;; esac
  echo "$(date '+%m-%d %H:%M') -> $s"; break
done
$B/kaggle/push_zeroshot_kiet.sh $T output >/dev/null 2>&1
grep -h "===" $B/kaggle/kernels_kiet/zeroshot/output/*.log 2>/dev/null | grep -i "answers\|vLLM ready\|total" | tail -5
ls $B/kaggle/kernels_kiet/zeroshot/output
cd $B && /data/work/kietda/local/NCKH/.venv/bin/python scripts/score_zeroshot.py
echo "$(date '+%m-%d %H:%M') done"
