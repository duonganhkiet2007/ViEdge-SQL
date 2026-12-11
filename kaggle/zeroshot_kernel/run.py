"""
"Qwen3.5-9B, zero-shot, our prompt" (one call per question, no ViEdge-SQL stage), on Kaggle 2x T4 under the
kazutojourney account. Prompts are built locally (scripts/build_zeroshot_prompts.py) and attached as the private dataset
kazutojourney/viedge-zeroshot-prompts. vLLM serve Qwen/Qwen3.5-9B fp16 TP=2 with the same flags as the BIRD / Spider
ViEdge runs; greedy (temperature 0), thinking off, max 2048 new tokens. Raw responses go to
/kaggle/working/resp_<set>.jsonl; SQL extraction and scoring are done locally (scripts/score_zeroshot.py).
"""
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CONFIG = {"vllm": "vllm==0.17.0", "max_num_seqs": 48, "max_model_len": 16384, "max_tokens": 2048, "workers": 32}
T0 = time.time()
OUT = "/kaggle/working"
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


def ask(row):
    body = {"model": "qwen3.5-9b", "temperature": 0.0, "max_tokens": CONFIG["max_tokens"], "seed": 2026,
            "messages": [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    for attempt in range(3):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
            r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
            ch = r["choices"][0]
            return {"i": row["i"], "db_id": row["db_id"], "response": ch["message"]["content"] or "",
                    "finish_reason": ch.get("finish_reason"), "usage": r.get("usage"), "error": None}
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(5)
    return {"i": row["i"], "db_id": row["db_id"], "response": "", "finish_reason": None, "usage": None, "error": err}


def main():
    print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv").stdout, flush=True)
    files = sorted(glob.glob("/kaggle/input/**/prompts_*.jsonl", recursive=True))
    print("prompt files:", files, flush=True)
    if not files:
        sys.exit("attach the viedge-zeroshot-prompts dataset")
    server = start_vllm()
    for f in files:
        name = os.path.basename(f)[len("prompts_"):-len(".jsonl")]
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        ts = time.time()
        with ThreadPoolExecutor(CONFIG["workers"]) as ex:
            res = list(ex.map(ask, rows))
        with open(f"{OUT}/resp_{name}.jsonl", "w", encoding="utf-8") as fo:
            for r in res:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"=== {name}: {len(res)} answers in {time.time() - ts:.0f}s, errors {sum(bool(r['error']) for r in res)}, "
              f"cut by length {sum(r['finish_reason'] == 'length' for r in res)} ===", flush=True)
    json.dump({"config": CONFIG, "model": "Qwen/Qwen3.5-9B", "files": files, "minutes": round(elapsed_min(), 1)},
              open(f"{OUT}/run_meta.json", "w"), indent=1)
    server.terminate()
    print(f"total {elapsed_min():.1f} min", flush=True)


if __name__ == "__main__":
    main()
