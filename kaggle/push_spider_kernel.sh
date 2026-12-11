#!/bin/bash
# Generate and push the Spider kernel (copy of push_kernel.sh for spider_kernel_template.py).
# Usage: push_spider_kernel.sh <name> <shard i/n> [limit] [extra run_spider args]
#   push_spider_kernel.sh spider-dev 0/1
set -e
K=/data/work/kietda/local/NCKH/.venv/bin/kaggle
HERE=/data/work/kietda/local/NCKH/bird_viedge/kaggle
name=$1; shard=$2; limit=${3:-0}; extra=${4:-}
D=$HERE/kernels/$name; mkdir -p $D
python3 - "$D" "$shard" "$limit" "$extra" <<'PY'
import json, sys
d, shard, limit, extra = sys.argv[1:]
cfg = {"shard": shard, "limit": int(limit), "extra_args": extra, "workers": 8,
       "vllm": "vllm==0.17.0", "max_num_seqs": 48, "max_model_len": 16384, "budget_min": 690}
src = open("/data/work/kietda/local/NCKH/bird_viedge/kaggle/spider_kernel_template.py").read()
open(f"{d}/run.py", "w").write(src.replace("__CONFIG__", json.dumps(cfg)))
slug = "viedge-" + d.rstrip("/").split("/")[-1]
json.dump({"id": f"kazutojourney/{slug}", "title": slug, "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["kazutojourney/spider-viedge-code", "kazutojourney/spider-dev-dbs"],
           "competition_sources": [], "kernel_sources": [], "model_sources": []},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("kernel", slug, cfg)
PY
$K kernels push -p $D
