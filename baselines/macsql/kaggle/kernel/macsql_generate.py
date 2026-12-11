# MAC-SQL (Selector -> Decomposer -> Refiner, Spider mode) with Qwen3.5-9B on ViText2SQL, Kaggle GPU T4 x2.
#
# Input (private dataset kazutojourney/macsql-vitext2sql-data, built by code/macsql/build_macsql_inputs.py):
#   macsql_db.tar.gz (67 Vietnamese DBs, <db>/<db>.sqlite), tables_vi.json, vitext_{dev,test}.json (Spider format),
#   macsql_vitext.patch (model call -> local vLLM), run_shards.py (parallel shards of MAC-SQL's own run.py).
# Model: vLLM serving Qwen3.5-9B, same model / vLLM version / flags / sampling as the ViPERSQL baselines
#   (temperature 0.1 = MAC-SQL's own GPT-4 setting, top_p 1, top_k -1, seed 2026, max_tokens 2000, thinking off).
#   max_model_len 16384 (longest MAC-SQL prompt ~14k characters + 2000 new tokens; does not change any answer).
# MAC-SQL: github.com/wbbeyourself/MAC-SQL @ 31a9df5 + patch, in its own Python 3.9 venv with its pinned requirements
#   (openai==0.28.1), run as run.sh's Spider command, one run.py process per shard.
# Steps: 1) smoke check on the first 10 dev questions (stop if fewer than 8 get a SQL); 2) full dev, then test.
# Output: /kaggle/working/macsql_out/<split>/shard_*/ (run.py output jsonl, log.txt, api_trace.json, ids.json),
#         macsql_smoke/, vllm_server.log, run_meta.json.

import glob
import json
import os
import subprocess
import sys
import time

# ----------------------------------------------------------------- config (edit here)
SPLITS = os.environ.get("MACSQL_SPLITS", "dev,test").split(",")
SHARDS = int(os.environ.get("MACSQL_SHARDS", "32"))
MODEL_ID = "Qwen/Qwen3.5-9B"
VLLM_SPEC = "vllm==0.33.0"
MAX_MODEL_LEN = 16384
GPU_UTIL = "0.90"
REPO, COMMIT = "https://github.com/wbbeyourself/MAC-SQL.git", "31a9df5e0d520be4769be57a4b9022e5e34a14f4"
CODE = "/tmp/MAC-SQL"
DB_REL = "data/vi_db"      # relative to CODE: Selector strips '/' from the path, so it must not be absolute
PY = "/tmp/macenv/bin/python"
# -------------------------------------------------------------------------------------

OUT = "/kaggle/working"
os.environ.setdefault("HF_HOME", "/tmp/hf")


def sh(cmd, check=False):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(f"failed: {cmd}")
    return r


def wait_http(url, proc, log, minutes):
    import requests
    for _ in range(minutes * 6):
        try:
            if requests.get(url, timeout=5).status_code == 200:
                return
        except Exception:
            pass
        if proc.poll() is not None:
            print(open(log).read()[-6000:])
            sys.exit(f"server for {url} exited")
        time.sleep(10)
    sys.exit(f"{url} did not come up")


def shard_run(inp, split, out, limit=0, shards=SHARDS, poll=60):
    cmd = [sys.executable, "-u", f"{inp}/run_shards.py", "--macsql", CODE, "--data", inp, "--db_path", DB_REL,
           "--out", out, "--split", split, "--shards", str(shards), "--python", PY, "--poll", str(poll)]
    if limit:
        cmd += ["--limit", str(limit)]
    t = time.time()
    subprocess.run(cmd, check=True)
    return time.time() - t


def collect(out, split):
    preds = {}
    for sh_ in sorted(glob.glob(f"{out}/{split}/shard_*")):
        ids = json.load(open(f"{sh_}/ids.json"))
        f = f"{sh_}/output_spider.json"
        if os.path.exists(f):
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    o = json.loads(line)
                    preds[ids[o["idx"]]] = o
    return preds


def main():
    t0 = time.time()
    print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv").stdout)
    inp = os.path.dirname(glob.glob("/kaggle/input/**/macsql_vitext.patch", recursive=True)[0])
    print("dataset:", inp, os.listdir(inp))

    # MAC-SQL in its own venv (openai==0.28.1 would clash with vLLM's openai)
    sh(f"git clone -q {REPO} {CODE} && git -C {CODE} checkout -q {COMMIT}", check=True)
    sh(f"git -C {CODE} apply {inp}/macsql_vitext.patch", check=True)
    # Kaggle unpacks the uploaded archive (…/macsql_db.tar.gz/vi_db or …/vi_db); accept either form
    dirs = [d for d in glob.glob("/kaggle/input/**/vi_db", recursive=True) if os.path.isdir(d)]
    if dirs:
        sh(f"mkdir -p {CODE}/data && cp -r {dirs[0]} {CODE}/{DB_REL}", check=True)
    else:
        sh(f"mkdir -p {CODE}/data && tar -xzf {glob.glob('/kaggle/input/**/macsql_db.tar.gz', recursive=True)[0]}"
           f" -C {CODE}/data", check=True)
    print("databases:", len(os.listdir(f"{CODE}/{DB_REL}")), flush=True)
    sh("pip install -q uv", check=True)
    sh("uv venv -q --python 3.9 /tmp/macenv", check=True)
    sh(f"uv pip install -q --python {PY} -r {CODE}/requirements.txt", check=True)
    print(sh(f"{PY} -c 'import openai; print(\"openai\", openai.version.VERSION)'").stdout, flush=True)
    print(f"MAC-SQL ready after {time.time() - t0:.0f}s", flush=True)

    # model server
    r = sh(f"pip install -q '{VLLM_SPEC}'")
    print(r.stdout[-1500:], r.stderr[-1500:])
    import vllm
    print("vllm", vllm.__version__, flush=True)
    # flashinfer JIT links with -lcuda; Kaggle ships only libcuda.so.1 (same workaround as the ViR2 kernel)
    with open("/tmp/find_libcuda.py", "w") as f:
        f.write("import re, torch\ntorch.zeros(1).cuda()\n"
                "for p in sorted({l.split()[-1] for l in open('/proc/self/maps') if re.search(r'/libcuda[.]so', l)}):\n"
                "    print(p)\n")
    libs = [l for l in sh(f"{sys.executable} /tmp/find_libcuda.py").stdout.split() if l.startswith("/")]
    if libs:
        os.makedirs("/tmp/cudalink", exist_ok=True)
        if not os.path.exists("/tmp/cudalink/libcuda.so"):
            os.symlink(libs[0], "/tmp/cudalink/libcuda.so")
        os.environ["LIBRARY_PATH"] = "/tmp/cudalink:" + os.environ.get("LIBRARY_PATH", "")
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, local_dir="/tmp/models/Qwen3.5-9B")
    llm_log = f"{OUT}/vllm_server.log"
    llm = subprocess.Popen(
        ["vllm", "serve", "/tmp/models/Qwen3.5-9B", "--dtype", "half", "--tensor-parallel-size", "2",
         "--max-model-len", str(MAX_MODEL_LEN), "--seed", "2026", "--gpu-memory-utilization", GPU_UTIL,
         "--port", "8000", "--host", "127.0.0.1", "--max-num-seqs", "128", "--reasoning-parser", "qwen3",
         "--enable-prefix-caching", "--served-model-name", "model",
         "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})],
        stdout=open(llm_log, "w"), stderr=subprocess.STDOUT)
    wait_http("http://127.0.0.1:8000/health", llm, llm_log, 60)
    print(f"Qwen up after {time.time() - t0:.0f}s", flush=True)
    os.environ.update(OPENAI_API_BASE="http://127.0.0.1:8000/v1", OPENAI_API_KEY="EMPTY", MODEL_NAME="model")

    meta = dict(model=MODEL_ID, vllm=vllm.__version__, dtype="half", max_model_len=MAX_MODEL_LEN, gpu_util=GPU_UTIL,
                sampling="temperature 0.1, top_p 1.0, top_k -1, seed 2026, max_tokens 2000, thinking off",
                macsql_commit=COMMIT, shards=SHARDS, runs={})

    # 1) smoke check: the first 10 dev questions must mostly come back with a SQL
    secs = shard_run(inp, "dev", f"{OUT}/macsql_smoke", limit=10, shards=10, poll=15)
    smoke = collect(f"{OUT}/macsql_smoke", "dev")
    ok = sum(1 for o in smoke.values() if o.get("pred") and not str(o["pred"]).startswith("error"))
    print(f"smoke: {ok}/10 with a SQL in {secs:.0f}s", flush=True)
    for i in sorted(smoke)[:3]:
        o = smoke[i]
        print(f"  [{i}] {o['query']}\n      pred: {o.get('pred')}\n      pruned={o.get('pruned')} "
              f"fixed={o.get('fixed')} try_times={o.get('try_times')}", flush=True)
    meta["smoke"] = dict(with_sql=ok, seconds=round(secs))
    json.dump(meta, open(f"{OUT}/run_meta.json", "w"), indent=1)
    if ok < 8:
        print(open(llm_log).read()[-3000:])
        sys.exit("smoke check failed: fewer than 8/10 questions got a SQL")

    # 2) full splits
    for split in SPLITS:
        secs = shard_run(inp, split, f"{OUT}/macsql_out")
        res = collect(f"{OUT}/macsql_out", split)
        n_sql = sum(1 for o in res.values() if o.get("pred") and not str(o["pred"]).startswith("error"))
        meta["runs"][split] = dict(answered=len(res), with_sql=n_sql, seconds=round(secs),
                                   pruned=sum(bool(o.get("pruned")) for o in res.values()),
                                   refined=sum(bool(o.get("fixed")) for o in res.values()))
        json.dump(meta, open(f"{OUT}/run_meta.json", "w"), indent=1)
        print(f"{split}: {meta['runs'][split]}", flush=True)

    print("---- vLLM log (tail) ----")
    print(open(llm_log).read()[-2000:])
    llm.terminate()
    print(f"total {time.time() - t0:.0f}s")


main()
