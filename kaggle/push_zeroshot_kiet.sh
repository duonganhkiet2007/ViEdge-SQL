#!/bin/bash
# Push the zero-shot prompts dataset and kernel under the kazutojourney Kaggle account.
# Uses the default credentials (kazutojourney); $1 is ignored, kept for the same call shape.
# Usage: push_zeroshot_kazutojourney.sh <token file> data|kernel|status|output
set -e
# default kaggle credentials of this machine (kazutojourney)
K=/data/work/kietda/local/NCKH/.venv/bin/kaggle
B=/data/work/kietda/local/NCKH/bird_viedge
case "$2" in
data)
  D=$B/kaggle/stage_zeroshot; rm -rf $D; mkdir -p $D
  cp $B/zeroshot/prompts_spider.jsonl $B/zeroshot/prompts_bird.jsonl $D/
  cat > $D/dataset-metadata.json <<J
{"title": "viedge-zeroshot-prompts", "id": "kazutojourney/viedge-zeroshot-prompts", "licenses": [{"name": "other"}],
 "description": "Private. Zero-shot prompts (team prompt, full M-Schema) for Spider dev and BIRD dev."}
J
  $K datasets create -p $D ;;
kernel)
  D=$B/kaggle/kernels_kiet/zeroshot
  cat > $D/kernel-metadata.json <<J
{"id": "kazutojourney/viedge-zeroshot-qwen35", "title": "viedge-zeroshot-qwen35", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["kazutojourney/viedge-zeroshot-prompts"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
J
  $K kernels push -p $D ;;
status) $K kernels status kazutojourney/viedge-zeroshot-qwen35 ;;
output) mkdir -p $B/kaggle/kernels_kiet/zeroshot/output; $K kernels output kazutojourney/viedge-zeroshot-qwen35 -p $B/kaggle/kernels_kiet/zeroshot/output ;;
*) echo "usage: $0 <token file> data|kernel|status|output"; exit 1 ;;
esac
