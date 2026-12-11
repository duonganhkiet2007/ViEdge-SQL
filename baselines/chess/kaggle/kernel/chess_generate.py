# CHESS (CHESS_IR_SS_CG) with Qwen3.5-9B on ViText2SQL, Kaggle GPU T4 x2.
#
# Input (private dataset kazutojourney/chess-vitext2sql-data, built by code/chess/build_chess_inputs.py):
#   chess_db_root.tar.gz (67 Vietnamese DBs + CHESS's LSH / context vector DB), vitext_{dev,test}.json,
#   chess_vitext.patch (Qwen engines, bge-m3 embeddings, Qwen config), embed_server.py.
# Services: vLLM serving Qwen3.5-9B (same model/flags/decoding as the ViPERSQL baselines, max_tokens 4096) on :8000,
#           bge-m3 embeddings (sentence-transformers, fp16, GPU 1) on :8001.
# CHESS: github.com/ShayanTalaei/CHESS @ 3d6e835 + patch, in its own Python 3.11 venv with its pinned requirements,
#        run exactly like run/run_main_ir_ss_cg.sh (src/main.py ... --pick_final_sql true).
# Output: /kaggle/working/results/<split>/CHESS_IR_SS_CG_qwen/<data file stem>/<time>/ (CHESS's own layout:
#         -predictions.json, one execution-history JSON and one log per question), chess_<stem>.log, vllm/embed logs,
#         run_meta.json.

import glob
import json
import os
import re
import subprocess
import sys
import time

# ----------------------------------------------------------------- config (edit here)
SPLITS = os.environ.get("CHESS_SPLITS", "dev").split(",")
LIMIT = int(os.environ.get("CHESS_LIMIT", "10"))      # 10 = smoke run (first 10 dev questions, all on `architecture`)
NUM_WORKERS = int(os.environ.get("CHESS_WORKERS", "8"))
MODEL_ID = "Qwen/Qwen3.5-9B"
VLLM_SPEC = "vllm==0.33.0"
MAX_MODEL_LEN = 16384      # CHESS prompts are long (generate_candidate_one alone is ~35k characters)
GPU_UTIL = "0.80"          # leaves room for bge-m3 on GPU 1 (v2 at 0.85 failed: only 11.6/14.6 GiB free on GPU 1)
CHESS_REPO, CHESS_COMMIT = "https://github.com/ShayanTalaei/CHESS.git", "3d6e835f858d26885d21d4bc0215aeecf855efbe"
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


def main():
    t0 = time.time()
    print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv").stdout)
    inp = os.path.dirname(glob.glob("/kaggle/input/**/chess_vitext.patch", recursive=True)[0])
    print("dataset:", inp, os.listdir(inp))

    # databases + preprocessed indexes (writable copy: Chroma opens its directory read-write)
    if not os.path.exists("/tmp/chess_db_root"):
        # Kaggle unpacks the uploaded archive (…/chess_db_root/chess_db_root/dev_databases); accept either form
        tars = glob.glob("/kaggle/input/**/chess_db_root.tar.gz", recursive=True)
        dirs = glob.glob("/kaggle/input/**/dev_databases", recursive=True)
        if dirs:
            sh(f"mkdir -p /tmp/chess_db_root && cp -r {dirs[0]} /tmp/chess_db_root/", check=True)
        else:
            sh(f"tar -xzf {tars[0]} -C /tmp", check=True)
    n_db = len(os.listdir("/tmp/chess_db_root/dev_databases"))
    print("databases:", n_db, flush=True)

    # CHESS in its own venv (Kaggle's Python is too new for CHESS's pinned packages)
    sh(f"git clone -q {CHESS_REPO} /tmp/CHESS && git -C /tmp/CHESS checkout -q {CHESS_COMMIT}", check=True)
    sh(f"git -C /tmp/CHESS apply {inp}/chess_vitext.patch", check=True)
    sh("pip install -q uv", check=True)
    sh("uv venv -q --python 3.11 /tmp/chessenv", check=True)
    # CPU torch first: CHESS only needs torch as a dependency of sentence-transformers (embeddings come from :8001)
    sh("uv pip install -q --python /tmp/chessenv/bin/python --index-url https://download.pytorch.org/whl/cpu "
       "'torch==2.6.0+cpu'", check=True)
    sh("uv pip install -q --python /tmp/chessenv/bin/python -r /tmp/CHESS/requirements.txt 'torch==2.6.0+cpu' "
       "--index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu "
       "--index-strategy unsafe-best-match", check=True)
    open("/tmp/CHESS/.env", "w").write("DB_ROOT_PATH=/tmp/chess_db_root\nINDEX_SERVER_HOST=127.0.0.1\n"
                                       "INDEX_SERVER_PORT=0\nOPENAI_API_KEY=EMPTY\n"
                                       "LLM_BASE_URL=http://127.0.0.1:8000/v1\nEMBED_BASE_URL=http://127.0.0.1:8001/v1\n")
    os.makedirs(f"{OUT}/results", exist_ok=True)
    if not os.path.exists("/tmp/CHESS/results"):
        os.symlink(f"{OUT}/results", "/tmp/CHESS/results")
    print(f"CHESS ready after {time.time() - t0:.0f}s", flush=True)

    # model server + embedding server
    r = sh(f"pip install -q '{VLLM_SPEC}' sentence-transformers")
    print(r.stdout[-1500:], r.stderr[-1500:])
    import vllm
    print("vllm", vllm.__version__, flush=True)
    emb_log = f"{OUT}/embed_server.log"
    emb = subprocess.Popen([sys.executable, f"{inp}/embed_server.py", "--port", "8001", "--device", "cuda:1"],
                           stdout=open(emb_log, "w"), stderr=subprocess.STDOUT)
    wait_http("http://127.0.0.1:8001/health", emb, emb_log, 20)
    print(f"bge-m3 up after {time.time() - t0:.0f}s", flush=True)
    print(sh("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv").stdout, flush=True)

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
         "--port", "8000", "--host", "127.0.0.1", "--max-num-seqs", "64", "--reasoning-parser", "qwen3",
         "--enable-prefix-caching", "--served-model-name", "model",
         "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})],
        stdout=open(llm_log, "w"), stderr=subprocess.STDOUT)
    wait_http("http://127.0.0.1:8000/health", llm, llm_log, 60)
    print(f"Qwen up after {time.time() - t0:.0f}s", flush=True)

    meta = dict(model=MODEL_ID, vllm=vllm.__version__, dtype="half", max_model_len=MAX_MODEL_LEN, gpu_util=GPU_UTIL,
                llm_params="temperature per CHESS config, top_p 1.0, top_k -1, seed 2026, max_tokens 4096, thinking off",
                embeddings="BAAI/bge-m3 (sentence-transformers fp16, normalised)", chess_commit=CHESS_COMMIT,
                config="run/configs/CHESS_IR_SS_CG_qwen.yaml", num_workers=NUM_WORKERS, limit=LIMIT, runs={})
    for split in SPLITS:
        items = json.load(open(glob.glob(f"/kaggle/input/**/vitext_{split}.json", recursive=True)[0]))
        stem = f"vitext_{split}" + (f"_first{LIMIT}" if LIMIT else "")
        if LIMIT:
            items = items[:LIMIT]
        data_path = f"/tmp/{stem}.json"
        json.dump(items, open(data_path, "w"), ensure_ascii=False)
        print(f"{stem}: {len(items)} questions on {sorted({x['db_id'] for x in items})[:5]}", flush=True)
        ts = time.time()
        log = f"{OUT}/chess_{stem}.log"
        p = subprocess.Popen(["/tmp/chessenv/bin/python", "-u", "src/main.py", "--data_mode", "dev",
                              "--data_path", data_path, "--config", "./run/configs/CHESS_IR_SS_CG_qwen.yaml",
                              "--num_workers", str(NUM_WORKERS), "--pick_final_sql", "true"],
                             cwd="/tmp/CHESS", stdout=open(log, "w"), stderr=subprocess.STDOUT)
        last = 0
        while p.poll() is None:
            time.sleep(60)
            done = len([f for f in glob.glob(f"{OUT}/results/dev/*/{stem}/*/*.json")
                        if re.match(r"\d+_", os.path.basename(f))])
            if done != last or int(time.time() - ts) % 600 < 60:
                print(f"  {stem}: {done}/{len(items)} questions  {time.time() - ts:.0f}s", flush=True)
                last = done
        print(f"{stem}: CHESS exited {p.returncode} after {time.time() - ts:.0f}s", flush=True)
        print(open(log).read()[-3000:])
        preds = glob.glob(f"{OUT}/results/dev/*/{stem}/*/-predictions.json")
        n_pred = sum(1 for v in json.load(open(preds[-1])).values() if v) if preds else 0
        meta["runs"][stem] = dict(n=len(items), predictions=n_pred, exit=p.returncode, seconds=round(time.time() - ts))
        json.dump(meta, open(f"{OUT}/run_meta.json", "w"), indent=1)
        print(f"{stem}: {n_pred}/{len(items)} predictions", flush=True)
    import requests
    print("embeddings:", requests.get("http://127.0.0.1:8001/health").json())
    print("---- vLLM log (tail) ----")
    print(open(llm_log).read()[-3000:])
    llm.terminate()
    emb.terminate()
    print(f"total {time.time() - t0:.0f}s")


main()
