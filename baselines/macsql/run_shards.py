"""Run MAC-SQL's own run.py (Spider mode, unchanged) on a split, in parallel shards.

run.py answers one question at a time; to keep the GPU busy the split is cut into contiguous shards and one run.py
process runs per shard, each with its own input file, output file and log folder (llm.py writes api_trace.json next to
the log file). Every question still goes through exactly the same Selector -> Decomposer -> Refiner chat.

run.py skips a question when an exception escapes the chat (it sleeps 20 s and goes on) and resumes the unfinished
ones when it is started again on the same output file: that is its own resume mechanism, used here as a second pass.

Layout: <out>/<split>/shard_<k>/{input.json, ids.json (local index -> split index), output_spider.json (run.py,
jsonl), log.txt, api_trace.json, stdout.txt}.

Usage (cwd anywhere): python run_shards.py --macsql <MAC-SQL dir> --data <dir with vitext_*.json, tables_vi.json>
        --db_path <databases dir, RELATIVE to the MAC-SQL dir> --out <dir> --split dev [--limit 10] [--shards 32]
        [--python <interpreter with MAC-SQL's requirements>]
The databases path must be relative: Selector does data_path.strip('/'), which breaks absolute paths.
"""
import argparse
import json
import os
import subprocess
import sys
import time


def shard_dirs(out, split):
    d = os.path.join(out, split)
    return sorted((os.path.join(d, x) for x in os.listdir(d) if x.startswith("shard_")),
                  key=lambda p: int(p.rsplit("_", 1)[1]))


def n_done(shard):
    f = os.path.join(shard, "output_spider.json")
    return sum(1 for line in open(f, encoding="utf-8") if line.strip()) if os.path.exists(f) else 0


def launch(a, shard):
    cmd = [a.python, "-u", "run.py", "--dataset_name", "spider", "--dataset_mode", a.split,
           "--input_file", os.path.join(shard, "input.json"), "--db_path", a.db_path,
           "--tables_json_path", os.path.join(a.data, "tables_vi.json"),
           "--output_file", os.path.join(shard, "output_spider.json"), "--log_file", os.path.join(shard, "log.txt")]
    return subprocess.Popen(cmd, cwd=a.macsql, stdout=open(os.path.join(shard, "stdout.txt"), "a"),
                            stderr=subprocess.STDOUT)


def run_pass(a, shards, total, label):
    t0 = time.time()
    procs = {s: launch(a, s) for s in shards}
    last = -1
    while any(p.poll() is None for p in procs.values()):
        time.sleep(a.poll)
        done = sum(n_done(s) for s in shard_dirs(a.out, a.split))
        if done != last:
            print(f"  {a.split} {label}: {done}/{total} questions  {time.time() - t0:.0f}s", flush=True)
            last = done
    bad = {os.path.basename(s): p.returncode for s, p in procs.items() if p.returncode}
    if bad:
        print(f"  {label}: run.py exit codes {bad} (see stdout.txt)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--macsql", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--db_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shards", type=int, default=32)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()
    a.out, a.data, a.macsql = map(os.path.abspath, (a.out, a.data, a.macsql))
    if os.sep in a.python:
        a.python = os.path.abspath(a.python)
    assert not os.path.isabs(a.db_path), "db_path must be relative to the MAC-SQL dir"

    items = json.load(open(os.path.join(a.data, f"vitext_{a.split}.json"), encoding="utf-8"))
    ids = list(range(len(items)))[: a.limit or None]
    k = min(a.shards, len(ids))
    size = -(-len(ids) // k)
    chunks = [ids[i:i + size] for i in range(0, len(ids), size)]
    for j, chunk in enumerate(chunks):
        d = os.path.join(a.out, a.split, f"shard_{j:02d}")
        os.makedirs(d, exist_ok=True)
        json.dump([items[i] for i in chunk], open(os.path.join(d, "input.json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
        json.dump(chunk, open(os.path.join(d, "ids.json"), "w"))
    shards = shard_dirs(a.out, a.split)
    print(f"{a.split}: {len(ids)} questions in {len(shards)} shards", flush=True)

    run_pass(a, shards, len(ids), "pass 1")
    missing = [s for s in shards if n_done(s) < len(json.load(open(os.path.join(s, "ids.json"))))]
    if missing:   # run.py's own resume: start it again on the same output file
        print(f"  {len(missing)} shards with skipped questions -> pass 2 (run.py resume)", flush=True)
        run_pass(a, missing, len(ids), "pass 2")
    done = sum(n_done(s) for s in shards)
    print(f"{a.split}: {done}/{len(ids)} questions answered", flush=True)


if __name__ == "__main__":
    main()
