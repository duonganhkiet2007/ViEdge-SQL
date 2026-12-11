#!/bin/bash
# Generate and push one shard kernel.
# Usage: push_kernel.sh <name> <sets> <shard i/n> [limit] [extra run_bird args]
#   push_kernel.sh smoke dev_en,vi300 0/1 12
#   push_kernel.sh dev-s0 dev_en 0/2
set -e
K=/data/work/kietda/local/NCKH/.venv/bin/kaggle
HERE=/data/work/kietda/local/NCKH/bird_viedge/kaggle
name=$1; sets=$2; shard=$3; limit=${4:-0}; extra=${5:-}
D=$HERE/kernels/$name; mkdir -p $D
python3 - "$D" "$sets" "$shard" "$limit" "$extra" <<'PY'
import json, sys
d, sets, shard, limit, extra = sys.argv[1:]
cfg = {"sets": sets, "shard": shard, "limit": int(limit), "extra_args": extra, "workers": 8,
       "vllm": "vllm==0.17.0", "max_num_seqs": 48, "max_model_len": 16384, "budget_min": 690}
src = open("/data/work/kietda/local/NCKH/bird_viedge/kaggle/kernel_template.py").read()
open(f"{d}/run.py", "w").write(src.replace("__CONFIG__", json.dumps(cfg)))
slug = "bird-viedge-" + d.rstrip("/").split("/")[-1]
json.dump({"id": f"kazutojourney/{slug}", "title": slug, "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "machine_shape": "NvidiaTeslaT4",
           "dataset_sources": ["kazutojourney/bird-viedge-code", "kazutojourney/bird-dev-dbs"],
           "competition_sources": [], "kernel_sources": [], "model_sources": []},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("kernel", slug, cfg)
PY
$K kernels push -p $D
