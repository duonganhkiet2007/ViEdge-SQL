import glob
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

STRICT_SYS = (
    "You are an expert SQLite database engineer. Your task is to translate a natural language question "
    "into a single, accurate, and executable SQLite query based on the provided database schema, "
    "value grounding, and hints.\n\n"
    "Strict Rules:\n"
    "1. SELECT Exactness: Only include the exact columns requested in the question, in the exact order "
    "they are mentioned. Do NOT add extra columns (like IDs or names) unless explicitly asked. Return "
    "separate columns (e.g., first name, last name) instead of concatenating them with `||` unless explicitly asked.\n"
    "2. Efficiency & Simplicity: Minimize SQL execution time while ensuring correctness. Avoid unnecessary "
    "JOINs, subqueries, or redundant clauses.\n"
    "3. SQLite Dialect Only: Use valid SQLite syntax (e.g., use strftime instead of YEAR/MONTH, LIKE instead of ILIKE).\n"
    "4. Grounding Faithfulness: Strictly use exact table names, column names, and string values from the "
    "provided schema and [Value Grounding].\n"
    "5. Output Format: Always enclose the final executable SQL query inside a single ```sql ... ``` code block."
)

print("=== Installing vllm==0.17.0 & hf_transfer ===", flush=True)
subprocess.run(
    'pip install -q "vllm==0.17.0" "huggingface_hub[hf_transfer]" > /tmp/pip.log 2>&1 || (tail -n 30 /tmp/pip.log; exit 1)',
    shell=True,
    check=True,
)

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
M = "/tmp/qwen35_9b"
from huggingface_hub import snapshot_download

print("=== Downloading Qwen/Qwen3.5-9B ===", flush=True)
snapshot_download(
    "Qwen/Qwen3.5-9B",
    local_dir=M,
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"],
)

# Link libcuda.so for FlashInfer on Kaggle T4
L = "/tmp/libcuda_link"
os.makedirs(L, exist_ok=True)
SRC = sorted(
    glob.glob("/usr/local/nvidia/lib64/libcuda.so.1")
    + glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so.1")
    + glob.glob("/usr/lib64/libcuda.so.1")
)
if not os.path.lexists(f"{L}/libcuda.so"):
    os.symlink(SRC[0], f"{L}/libcuda.so")
os.environ["LIBRARY_PATH"] = L + ":" + os.environ.get("LIBRARY_PATH", "")
os.environ["LD_LIBRARY_PATH"] = os.path.dirname(SRC[0]) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] = "2400"
os.environ["VLLM_RPC_TIMEOUT"] = "2400000"
os.environ["VLLM_ENGINE_ITERATION_TIMEOUT_S"] = "2400"

PORT = 8000
BASE_ARGS = [
    "vllm", "serve", M, "--served-model-name", "qwen3.5-9b", "--port", str(PORT),
    "--dtype", "half", "--tensor-parallel-size", "2", "--seed", "2026",
    "--max-num-seqs", "16", "--enable-prefix-caching",
]
MM0 = ["--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})]
CONFIGS = [
    ("nhanh", ["--max-model-len", "16384", "--gpu-memory-utilization", "0.93"] + MM0),
    ("an_toan", ["--max-model-len", "16384", "--gpu-memory-utilization", "0.88", "--enforce-eager"] + MM0),
]

def is_alive():
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
        return True
    except Exception:
        return False

def warmup():
    body = {
        "model": "qwen3.5-9b", "temperature": 0.0, "max_tokens": 5,
        "messages": [{"role": "user", "content": "1+1=?"}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        )
        urllib.request.urlopen(req, timeout=2400).read()
        return is_alive()
    except Exception:
        return False

proc = None
for cname, cargs in CONFIGS:
    print(f"=== Starting vLLM ({cname}) ===", flush=True)
    log_f = f"/tmp/vllm_{cname}.log"
    proc = subprocess.Popen(BASE_ARGS + cargs, stdout=open(log_f, "w"), stderr=subprocess.STDOUT)
    for _ in range(240):
        time.sleep(5)
        if is_alive() or proc.poll() is not None:
            break
    if is_alive() and warmup():
        print(f"=== vLLM READY ({cname}) ===", flush=True)
        break
    print(f"=== vLLM failed ({cname}), tail: ===", flush=True)
    print(open(log_f).read()[-1500:], flush=True)
    proc.kill()
    proc.wait()
else:
    raise RuntimeError("All vLLM configs failed on 2xT4!")

# Locate prompts.json from mounted dataset
prompt_files = glob.glob("/kaggle/input/**/prompts.json", recursive=True)
assert prompt_files, f"No prompts.json found in /kaggle/input: {os.listdir('/kaggle/input')}"
items = json.load(open(prompt_files[0], encoding="utf-8"))
print(f"=== Loaded {len(items)} prompts from {prompt_files[0]} ===", flush=True)

def call_one(it):
    body = {
        "model": "qwen3.5-9b",
        "messages": [
            {"role": "system", "content": STRICT_SYS},
            {"role": "user", "content": it["prompt"]},
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(body).encode("utf-8")
    for att in range(4):
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read().decode("utf-8"))
                txt = (resp["choices"][0]["message"]["content"] or "").strip()
                return {"idx": it["idx"], "db_id": it["db_id"], "prompt": it["prompt"], "response": txt}
        except Exception as e:
            time.sleep(1.5 * (att + 1))
    return {"idx": it["idx"], "db_id": it["db_id"], "prompt": it["prompt"], "response": ""}

out_path = "/kaggle/working/results.json"
results = [None] * len(items)
t0 = time.time()
done = 0
with ThreadPoolExecutor(max_workers=16) as ex:
    futs = {ex.submit(call_one, it): i for i, it in enumerate(items)}
    for fut in as_completed(futs):
        i = futs[fut]
        results[i] = fut.result()
        done += 1
        if done % 100 == 0 or done == len(items):
            el = time.time() - t0
            print(f"[{done}/{len(items)}] ({done/max(0.1,el):.2f} q/s)", flush=True)
            json.dump([r for r in results if r is not None], open(out_path, "w", encoding="utf-8"), ensure_ascii=False)

json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(f"=== DONE {len(results)} items in {time.time()-t0:.1f}s -> {out_path} ===", flush=True)
proc.terminate()
proc.wait(timeout=15)
