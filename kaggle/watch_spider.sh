#!/bin/bash
# Wait for kernel viedge-spider-dev, download its output, score EN vs VI (scripts/score_spider.py).
K=/data/work/kietda/local/NCKH/.venv/bin/kaggle
B=/data/work/kietda/local/NCKH/bird_viedge
O=$B/kaggle/kernels/spider-dev/output
while true; do
  s=$($K kernels status kazutojourney/viedge-spider-dev 2>&1 | tail -1)
  case "$s" in *RUNNING*|*QUEUED*) sleep 180; continue;; esac
  echo "$(date '+%m-%d %H:%M') -> $s"; break
done
mkdir -p $O && $K kernels output kazutojourney/viedge-spider-dev -p $O >/dev/null 2>&1
grep -h "finished\|skipped\|\[error\]" $O/phase_b.log | tail -5
wc -l $O/outputs/cands_spider_dev_*.jsonl
cd $B && /data/work/kietda/local/NCKH/.venv/bin/python scripts/score_spider.py --en $O/outputs/cands_spider_dev_*.jsonl
echo "$(date '+%m-%d %H:%M') done"
