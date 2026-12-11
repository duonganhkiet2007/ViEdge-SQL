#!/bin/bash
# One Kaggle GPU kernel at a time: wait for the current one to end, download its output into
# kaggle/kernels/<name>/output/, then push the next one in the queue.
K=/data/work/kietda/local/NCKH/.venv/bin/kaggle
B=/data/work/kietda/local/NCKH/bird_viedge
current=dev-s0
queue=("dev-s1 dev_en 1/3" "vi300 vi300 0/1")
while [ -n "$current" ]; do
  sleep 120
  s=$($K kernels status kazutojourney/bird-viedge-$current 2>&1 | tail -1)
  case "$s" in *RUNNING*|*QUEUED*) continue;; esac
  echo "$(date '+%m-%d %H:%M') $current -> $s"
  mkdir -p $B/kaggle/kernels/$current/output
  $K kernels output kazutojourney/bird-viedge-$current -p $B/kaggle/kernels/$current/output >/dev/null 2>&1
  grep -h 'Maj@7' $B/kaggle/kernels/$current/output/eval.log 2>/dev/null
  if [[ "$s" == *CANCEL* ]]; then echo "  $current was cancelled by hand: stopping the queue"; break; fi
  current=""
  if [ ${#queue[@]} -gt 0 ]; then
    set -- ${queue[0]}; queue=("${queue[@]:1}")
    for try in $(seq 1 30); do
      out=$(cd $B && ./kaggle/push_kernel.sh "$1" "$2" "$3" 2>&1 | tail -1); echo "  push $1: $out"
      [[ "$out" == *successfully* ]] && { current=$1; break; }; sleep 120
    done
  fi
done
echo "$(date '+%m-%d %H:%M') queue finished"
