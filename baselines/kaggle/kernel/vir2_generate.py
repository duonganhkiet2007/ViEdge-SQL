# ViPERSQL baselines, Pha 2: generate SQL for pre-built prompts with Qwen on Kaggle (GPU T4 x2).
#
# Input : a PRIVATE Kaggle dataset with prompts_<run>_<split>.jsonl (built by code/build_prompts.py with
#         ViPERSQL's own code; one user message per prompt); <run> = zeroshot, cot, random_s1, dicl, vir2, ...
#         (the older layout prompts_<split>.jsonl is read as run "vir2").
# Output: /kaggle/working/<run>/responses_<split>.jsonl  {"i", "response", "finish_reason", "usage", "error"},
#         appended as each answer arrives (a crash keeps what is done), progress printed every 200 answers;
#         /kaggle/working/run_meta.json (rewritten after every split)
# Sampling follows the ViR2 paper / ViPERSQL defaults: temperature 0.1, top_p 1.0, max_tokens 2000.
# Qwen3.5-9B ships no generation_config.json, so unspecified parameters would get vLLM defaults
# (temperature 1.0): every sampling parameter is sent explicitly.
# A run named <base>_sc<N> (e.g. cot_sc7) is self-consistency: the same prompts, N samples per question in one
# request (vLLM n=N, seed 2026 per request; the run stops if the N samples come back identical), temperature SC_TEMPERATURE, max_tokens SC_MAX_TOKENS;
# the record holds "responses"/"finish_reasons" lists. Voting by execution result is done locally (code/vote_sc.py).
# <base>_sc<N>_retry: the same, for SOME questions only (those whose request timed out), with a 1 h request timeout.

import glob
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# ----------------------------------------------------------------- config (edit here)
MODEL_ID = os.environ.get("VIR2_MODEL", "Qwen/Qwen3.5-9B")   # must be the same model as the team's method
DTYPE = "half"            # T4 has no bf16
TP = 2                    # tensor parallel over the two T4
MAX_MODEL_LEN = 8192
SPLITS = ["dev", "test"]
RUN_ORDER = ["zeroshot", "dicl", "random_s1", "random_s2", "random_s3", "vir2", "cot"]  # others after, by name
EXPECTED = {"dev": 954, "test": 1908}
LIMIT = int(os.environ.get("VIR2_LIMIT", "0"))   # 0 = all; e.g. 10 for a smoke run
SEED = 2026
TEMPERATURE, TOP_P, MAX_TOKENS = 0.1, 1.0, 2000
CONCURRENCY = 32
SC_TEMPERATURE, SC_MAX_TOKENS = 0.7, 4096
VLLM_SPEC = os.environ.get("VIR2_VLLM", "vllm==0.33.0")  # same as the team's tested host notebook (T4 x2, fp16)
MODEL_DIR = "/tmp/models/Qwen3.5-9B"
# -------------------------------------------------------------------------------------

OUT = "/kaggle/working"
os.environ.setdefault("HF_HOME", "/tmp/hf")


# A run named <base>_rerun<N>k is a re-generation of SOME questions only (e.g. those cut at max_tokens),
# with max_tokens = N * 1024; everything else is unchanged. Its id set is not checked against the full split.
def run_max_tokens(run):
    m = re.search(r"_rerun(\d+)k$", run)
    return int(m.group(1)) * 1024 if m else SC_MAX_TOKENS if sc_n(run) > 1 else MAX_TOKENS


def sc_n(run):
    m = re.search(r"_sc(\d+)(?:_retry)?$", run)
    return int(m.group(1)) if m else 1


def is_partial(run):
    return re.search(r"_rerun\d+k$|_retry$", run) is not None


def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=False, capture_output=True, text=True)


def find_prompts():
    """{(run, split): path} for every prompts file in the attached dataset."""
    found = {}
    for f in sorted(glob.glob("/kaggle/input/**/prompts_*.jsonl", recursive=True)):
        m = re.fullmatch(r"prompts_(?:(.+)_)?(dev|test)\.jsonl", os.path.basename(f))
        if m:
            found[(m.group(1) or "vir2", m.group(2))] = f
    if not found:
        sys.exit("no prompts_*.jsonl under /kaggle/input: attach the private prompts dataset")
    return found


def run_key(run):
    return (RUN_ORDER.index(run) if run in RUN_ORDER else len(RUN_ORDER), run)


def main():
    t0 = time.time()
    print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv").stdout)
    r = sh(f"pip install -q '{VLLM_SPEC}'")
    print(r.stdout[-2000:], r.stderr[-2000:])
    import requests
    import vllm
    print("vllm", vllm.__version__, flush=True)

    prompts = find_prompts()   # checked before the GPU-heavy part
    jobs = sorted(prompts, key=lambda rs: (run_key(rs[0]), SPLITS.index(rs[1])))
    for run, split in jobs:
        n = sum(1 for _ in open(prompts[(run, split)]))
        print(f"{run} {split}: {n} prompts", flush=True)
        if not LIMIT and not is_partial(run) and n != EXPECTED[split]:
            sys.exit(f"{run} {split} has {n} prompts, expected {EXPECTED[split]}: wrong dataset version")
    # flashinfer JIT-compiles Qwen3.5's RMSNorm on first use and links with -lcuda; Kaggle images ship only
    # libcuda.so.1 (driver), not the libcuda.so link name, so give the linker one.
    with open("/tmp/find_libcuda.py", "w") as f:
        f.write("import re, torch\n"
                "torch.zeros(1).cuda()\n"
                "for p in sorted({l.split()[-1] for l in open('/proc/self/maps') if re.search(r'/libcuda[.]so', l)}):\n"
                "    print(p)\n")
    libs = [l for l in sh(f"{sys.executable} /tmp/find_libcuda.py").stdout.split() if l.startswith("/")]
    libs += sorted(glob.glob("/usr/local/nvidia/lib64/libcuda.so*") + glob.glob("/usr/lib64-nvidia/libcuda.so*")
                   + glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so*"))
    print("libcuda candidates:", libs, "LD_LIBRARY_PATH=", os.environ.get("LD_LIBRARY_PATH"))
    if libs:
        os.makedirs("/tmp/cudalink", exist_ok=True)
        if not os.path.exists("/tmp/cudalink/libcuda.so"):
            os.symlink(libs[0], "/tmp/cudalink/libcuda.so")
        os.environ["LIBRARY_PATH"] = "/tmp/cudalink:" + os.environ.get("LIBRARY_PATH", "")
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"   # unsupported on compute capability 7.5
    from huggingface_hub import snapshot_download
    ts = time.time()
    snapshot_download(MODEL_ID, local_dir=MODEL_DIR)
    print(f"model downloaded in {time.time() - ts:.0f}s", flush=True)
    log = open(f"{OUT}/vllm_server.log", "w")
    server = subprocess.Popen(
        ["vllm", "serve", MODEL_DIR, "--dtype", DTYPE,
         "--tensor-parallel-size", str(TP), "--max-model-len", str(MAX_MODEL_LEN), "--seed", str(SEED),
         "--gpu-memory-utilization", "0.90", "--port", "8000", "--host", "127.0.0.1",
         # as in the team's host notebook: T4 x2 fits only ~180 linear-attention states (< default 256);
         # the qwen3 reasoning parser keeps any thinking out of `content`
         "--max-num-seqs", "128", "--reasoning-parser", "qwen3", "--enable-prefix-caching",
         "--served-model-name", "model",
         "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})],  # text only
        stdout=log, stderr=subprocess.STDOUT)
    for _ in range(360):  # up to 60 min for download + load
        try:
            if requests.get("http://localhost:8000/health", timeout=5).status_code == 200:
                break
        except Exception:
            pass
        if server.poll() is not None:
            log.flush()
            print(open(f"{OUT}/vllm_server.log").read()[-6000:])
            sys.exit("vLLM server exited")
        time.sleep(10)
    else:
        sys.exit("vLLM server did not come up")
    print(f"server up after {time.time() - t0:.0f}s", flush=True)

    def call(rec, max_tokens, n=1):
        body = dict(model="model", messages=[{"role": "user", "content": rec["prompt"]}], n=n,
                    temperature=SC_TEMPERATURE if n > 1 else TEMPERATURE, top_p=TOP_P, max_tokens=max_tokens, seed=SEED,
                    top_k=-1, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                    chat_template_kwargs={"enable_thinking": False})
        for attempt in range(3):
            try:
                j = requests.post("http://localhost:8000/v1/chat/completions", json=body,
                                  timeout=3600 if n > 1 else 600).json()
                if n > 1:
                    chs = sorted(j["choices"], key=lambda c: c["index"])
                    assert len(chs) == n, f"{len(chs)} choices"
                    return dict(i=rec["i"], responses=[c["message"]["content"] or "" for c in chs],
                                finish_reasons=[c.get("finish_reason") for c in chs], usage=j.get("usage"), error=None)
                ch = j["choices"][0]
                return dict(i=rec["i"], response=ch["message"]["content"] or "", finish_reason=ch.get("finish_reason"),
                            reasoning=ch["message"].get("reasoning") or ch["message"].get("reasoning_content"),
                            usage=j.get("usage"), error=None)
            except Exception as e:
                err = repr(e)
                time.sleep(5)
        if n > 1:
            return dict(i=rec["i"], responses=[""] * n, finish_reasons=[None] * n, usage=None, error=err)
        return dict(i=rec["i"], response="", finish_reason=None, usage=None, error=err)

    meta = dict(model=MODEL_ID, dtype=DTYPE, tensor_parallel=TP, vllm=vllm.__version__, seed=SEED,
                temperature=TEMPERATURE, top_p=TOP_P, top_k=-1, max_tokens=MAX_TOKENS, enable_thinking=False,
                vllm_flags="--max-num-seqs 128 --reasoning-parser qwen3 --enable-prefix-caching", gpu=sh("nvidia-smi --query-gpu=name --format=csv,noheader").stdout.strip(),
                limit=LIMIT, runs={})
    for run, split in jobs:
        recs = [json.loads(l) for l in open(prompts[(run, split)], encoding="utf-8") if l.strip()]
        recs.sort(key=lambda r: r["i"])
        if not LIMIT and not is_partial(run) and [r["i"] for r in recs] != list(range(EXPECTED[split])):
            sys.exit(f"{run} {split}: ids are not 0..{EXPECTED[split] - 1}")
        if LIMIT:
            recs = recs[:LIMIT]
        os.makedirs(f"{OUT}/{run}", exist_ok=True)
        ts, res, n = time.time(), [], sc_n(run)
        with open(f"{OUT}/{run}/responses_{split}.jsonl", "w", encoding="utf-8") as f, \
                ThreadPoolExecutor(CONCURRENCY if n == 1 else max(4, 128 // n)) as ex:
            for fut in as_completed([ex.submit(call, r, run_max_tokens(run), n) for r in recs]):
                r = fut.result()
                res.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if len(res) % 200 == 0:
                    print(f"  {run} {split}: {len(res)}/{len(recs)}  {time.time() - ts:.0f}s", flush=True)
                if n > 1 and len(res) == 20 and all(len(set(x["responses"])) == 1 for x in res if not x["error"]):
                    ex.shutdown(wait=False, cancel_futures=True)
                    server.terminate()
                    sys.exit(f"{run}: the {n} samples are identical for 20 questions: sampling is not working")
        n_err = sum(bool(r["error"]) for r in res)
        n_len = sum(fr == "length" for r in res for fr in (r["finish_reasons"] if n > 1 else [r["finish_reason"]]))
        meta["runs"].setdefault(run, {})[split] = dict(n=len(res), max_tokens=run_max_tokens(run), errors=n_err,
                                                       finish_length=n_len, samples=n,
                                                       temperature=SC_TEMPERATURE if n > 1 else TEMPERATURE,
                                                       seconds=round(time.time() - ts))
        json.dump(meta, open(f"{OUT}/run_meta.json", "w"), indent=1)
        print(f"{run} {split}: {len(res)} responses, {n_err} errors, {n_len} cut by length, {time.time() - ts:.0f}s",
              flush=True)
        for r in sorted(res, key=lambda r: r["i"])[:2]:
            print("  ", r["i"], repr((r["responses"][0] if n > 1 else r["response"])[:200]))
    log.flush()
    print("---- vLLM server log (tail) ----")
    print(open(f"{OUT}/vllm_server.log").read()[-4000:])
    server.terminate()
    print(f"total {time.time() - t0:.0f}s")


main()
