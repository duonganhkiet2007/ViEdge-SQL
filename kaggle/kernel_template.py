"""
ViEdge-SQL on BIRD dev, one Kaggle kernel (2x T4) = one shard.

  phase A  (GPU, before vLLM): build BIRD indices with BGE-M3 and pre-encode every query text -> emb cache
  phase B  vLLM serve Qwen/Qwen3.5-9B fp16 TP=2 (same flags as the ViText2SQL Kaggle runs), then run_bird.py
           with the embedder on CPU, then eval_bird.py; everything lands in /kaggle/working.

CONFIG below is filled in by kaggle/push_kernel.sh.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

CONFIG = __CONFIG__

T0 = time.time()
OUT = "/kaggle/working"
WORK = "/tmp/bird_viedge"
DB_DIR = "/tmp/bird_dbs"
IDX = f"{OUT}/indices"
EMB_CACHE = f"{OUT}/indices/emb_cache.pkl"
MODEL_DIR = "/tmp/qwen35_9b"
PORT = 8000
os.environ.setdefault("HF_HOME", "/tmp/hf")


def sh(cmd, check=False):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
        if check:
            sys.exit(f"command failed: {cmd}")
    return r


def elapsed_min():
    return (time.time() - T0) / 60


# ------------------------------------------------------------------ inputs (code dataset + DB dataset)
def unpack_inputs():
    print("inputs:", sh("find /kaggle/input -maxdepth 4 | head -50").stdout, flush=True)
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):  # in case Kaggle kept the archives
        sh(f"mkdir -p /tmp/unz && unzip -q -o '{z}' -d /tmp/unz/{os.path.basename(z)[:-4]}")
    roots = ["/kaggle/input", "/tmp/unz"]

    def find(pattern):
        for r in roots:
            hits = sorted(glob.glob(f"{r}/**/{pattern}", recursive=True))
            if hits:
                return hits[0]
        return None

    os.makedirs(WORK, exist_ok=True)
    for sub, marker in (("src", "multi_generator.py"), ("scripts", "run_bird.py"), ("data", "dev_en.json")):
        hit = find(f"{sub}/{marker}") or find(marker)
        if not hit:
            sys.exit(f"{marker} not found: attach the bird-viedge-code dataset")
        shutil.copytree(os.path.dirname(hit), f"{WORK}/{sub}", dirs_exist_ok=True)

    sq = find("california_schools.sqlite")
    if not sq:
        sys.exit("BIRD databases not found: attach the bird-dev-dbs dataset")
    db_root = os.path.dirname(os.path.dirname(sq))
    if not os.path.isdir(DB_DIR):
        shutil.copytree(db_root, DB_DIR)  # writable copy: sqlite read-only mode on a read-only mount can fail
    print("code:", sorted(os.listdir(WORK)), "dbs:", sorted(os.listdir(DB_DIR)), flush=True)


def run_bird(extra, log_name):
    cmd = (f"cd {WORK} && {sys.executable} scripts/run_bird.py --data-dir {WORK}/data --db-dir {DB_DIR} "
           f"--idx-dir {IDX} --emb-cache {EMB_CACHE} --out-dir {OUT}/outputs --sets {CONFIG['sets']} "
           f"--shard {CONFIG['shard']} --limit {CONFIG['limit']} {CONFIG.get('extra_args', '')} {extra} "
           f"2>&1 | tee {OUT}/{log_name}")
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True).returncode


# ------------------------------------------------------------------ phase A: indices on GPU
def phase_a():
    sh("pip install -q rank_bm25 sentence-transformers", check=True)
    os.makedirs(IDX, exist_ok=True)
    rc = run_bird("--build-only --embed-device cuda", "phase_a.log")
    if rc != 0:
        sys.exit("phase A failed")
    print(f"phase A done at {elapsed_min():.1f} min", flush=True)


# ------------------------------------------------------------------ phase B: vLLM
def link_libcuda():
    # flashinfer JIT links with -lcuda; Kaggle images ship only libcuda.so.1
    libs = sorted(glob.glob("/usr/local/nvidia/lib64/libcuda.so*") + glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so*")
                  + glob.glob("/usr/lib64-nvidia/libcuda.so*") + glob.glob("/usr/lib64/libcuda.so*"))
    print("libcuda candidates:", libs, flush=True)
    if libs:
        os.makedirs("/tmp/cudalink", exist_ok=True)
        if not os.path.lexists("/tmp/cudalink/libcuda.so"):
            os.symlink(libs[0], "/tmp/cudalink/libcuda.so")
        os.environ["LIBRARY_PATH"] = "/tmp/cudalink:" + os.environ.get("LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = os.path.dirname(libs[0]) + ":" + os.environ.get("LD_LIBRARY_PATH", "")


def alive():
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
        return True
    except Exception:
        return False


def warmup():
    body = {"model": "qwen3.5-9b", "temperature": 0.0, "max_tokens": 5,
            "messages": [{"role": "user", "content": "1+1=?"}], "chat_template_kwargs": {"enable_thinking": False}}
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
        print("warmup:", urllib.request.urlopen(req, timeout=2400).read()[:300], flush=True)
        return True
    except Exception as e:
        print("warmup failed:", e, flush=True)
        return False


def start_vllm():
    sh(f"pip install -q '{CONFIG['vllm']}' 'huggingface_hub[hf_transfer]'", check=True)
    print("vllm", sh(f"{sys.executable} -c 'import vllm; print(vllm.__version__)'").stdout, flush=True)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import snapshot_download

    ts = time.time()
    snapshot_download("Qwen/Qwen3.5-9B", local_dir=MODEL_DIR,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
    print(f"model downloaded in {time.time() - ts:.0f}s", flush=True)
    link_libcuda()
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "2400"
    os.environ["VLLM_RPC_TIMEOUT"] = "2400000"
    os.environ["VLLM_ENGINE_ITERATION_TIMEOUT_S"] = "2400"
    base = ["vllm", "serve", MODEL_DIR, "--served-model-name", "qwen3.5-9b", "--port", str(PORT), "--host", "127.0.0.1",
            "--dtype", "half", "--tensor-parallel-size", "2", "--seed", "2026",
            "--max-num-seqs", str(CONFIG["max_num_seqs"]), "--enable-prefix-caching",
            "--max-model-len", str(CONFIG["max_model_len"]),
            "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})]
    for name, extra in [("fast", ["--gpu-memory-utilization", "0.93"]),
                        ("safe", ["--gpu-memory-utilization", "0.88", "--enforce-eager"])]:
        log = f"{OUT}/vllm_{name}.log"
        print(f"=== starting vLLM ({name}) at {elapsed_min():.1f} min ===", flush=True)
        proc = subprocess.Popen(base + extra, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        for _ in range(360):
            time.sleep(5)
            if alive() or proc.poll() is not None:
                break
        if alive() and warmup():
            print(f"=== vLLM ready ({name}) at {elapsed_min():.1f} min ===", flush=True)
            return proc
        print(open(log).read()[-4000:], flush=True)
        proc.kill()
        proc.wait()
    sys.exit("vLLM did not start")


def main():
    print("CONFIG", json.dumps(CONFIG), flush=True)
    print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv").stdout, flush=True)
    unpack_inputs()
    phase_a()
    server = start_vllm()
    with open(f"{WORK}/endpoints.json", "w") as f:
        json.dump([{"name": "local", "url": f"http://127.0.0.1:{PORT}", "key": "EMPTY"}], f)
    deadline = CONFIG["budget_min"] - elapsed_min()
    print(f"=== phase B at {elapsed_min():.1f} min, deadline for new questions in {deadline:.0f} min ===", flush=True)
    run_bird(f"--endpoints {WORK}/endpoints.json --embed-device cpu --workers {CONFIG['workers']} "
             f"--deadline-min {deadline:.0f}", "phase_b.log")
    server.terminate()

    for s in CONFIG["sets"].split(","):
        files = sorted(glob.glob(f"{OUT}/outputs/cands_{s}*.jsonl"))
        if files:
            subprocess.run(f"cd {WORK} && {sys.executable} scripts/eval_bird.py --set {s} --data-dir {WORK}/data "
                           f"--db-dir {DB_DIR} --procs 4 --cands {' '.join(files)} 2>&1 | tee -a {OUT}/eval.log", shell=True)
    shutil.rmtree(f"{IDX}", ignore_errors=True)  # indices are rebuilt per run; keep the output small
    print(f"total {elapsed_min():.1f} min", flush=True)


if __name__ == "__main__":
    main()
