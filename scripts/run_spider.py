#!/usr/bin/env python3
"""
ViEdge-SQL (Phong, dail_sql_vi @ 2f4768b, 7-candidate v2 + Self-Refine D + weighted Maj@7) on English Spider dev.

Same settings as Phong's MultiSpider-VI dev run (scripts/run_multi_generator_v2.py --data-dir data/multispider_vi,
Qwen3.5-9B, Maj@7 82.11): src/ in its original "vitext2sql" mode (no BIRD switch is turned on), M-Schema v3,
index subdir bge_m3_indices_v3, k-shot 3, think max tokens 1536, execution timeout 10 s. Only the language changes:
English question, English natural names in tables.json, English few-shot pool (Spider train, 8659).
Kaggle additions (do not change the prompts): indices in a writable --idx-dir and only for the 20 dev DBs (all
indices are per DB), pre-encoded query embeddings (--build-only on GPU, then --emb-cache), --shard,
--deadline-min, and one failing question does not stop the run.

Usage (from bird_viedge/):
  python3 scripts/run_spider.py --build-only --embed-device cuda --emb-cache idx/emb_cache.pkl
  python3 scripts/run_spider.py --endpoints endpoints.json --emb-cache idx/emb_cache.pkl
Output: <out-dir>/cands_spider_dev_s<i>of<n>.jsonl (one record per question, resumable).
"""
import argparse
import json
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import multi_generator  # noqa: E402
from src.mschema_preproc import MSchemaPreprocessor  # noqa: E402
from run_bird import HashEmbedder, load_emb_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data_spider"))
    ap.add_argument("--db-dir", default="/data/work/kietda/local/NCKH/data/spider_data/database")
    ap.add_argument("--idx-dir", default=str(ROOT / "indices_spider"))
    ap.add_argument("--split", default="dev")
    ap.add_argument("--endpoints", default=str(ROOT / "endpoints.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--k-shot", type=int, default=3)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--think-max-tokens", type=int, default=1536)
    ap.add_argument("--request-timeout", type=int, default=900)
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--embed-device", default="cpu")
    ap.add_argument("--emb-cache", default="")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--deadline-min", type=float, default=0)
    args = ap.parse_args()

    t_start = time.time()
    data_dir = Path(args.data_dir)
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    tables_by_id = {t["db_id"]: t for t in json.load(open(data_dir / "tables.json", encoding="utf-8"))}
    train_items = json.load(open(data_dir / "train.json", encoding="utf-8"))
    items = json.load(open(data_dir / f"{args.split}.json", encoding="utf-8"))
    if args.limit > 0:
        items = items[: args.limit]
    todo_all = [i for i in range(len(items)) if i % shard_n == shard_i]

    print(f"=== Loading {args.embed_model} on {args.embed_device} ===", flush=True)
    if args.embed_model == "dummy:hash":
        embedder = HashEmbedder()
    else:
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(args.embed_model, device=args.embed_device)
        if args.embed_device.startswith("cuda"):
            embedder.half()

    t0 = time.time()
    preproc = MSchemaPreprocessor(
        processed_dir=data_dir,
        tables_by_id=tables_by_id,
        train_items=train_items,
        embedder=embedder,
        index_subdir="bge_m3_indices_v3",
        v3_mode=True,
        db_dir=Path(args.db_dir),
        idx_dir=Path(args.idx_dir),
        index_db_ids={x["db_id"] for x in items},
    )
    print(f"=== indices ready in {time.time() - t0:.0f}s ({args.idx_dir}) ===", flush=True)
    load_emb_cache(preproc, args.emb_cache)

    if args.build_only:
        t0 = time.time()
        before = set(preproc._q_emb_cache)
        preproc.prewarm_queries([items[i]["question"] for i in todo_all])
        preproc.prewarm_queries([preproc._quick_mask_question(items[i]["db_id"], items[i]["question"]) for i in todo_all])
        n_chars = 0
        for i in todo_all:
            p, _, _ = multi_generator.build_shared_prefix(preproc, items[i], k_shot=args.k_shot)
            n_chars += len(p)
        new = {k: preproc._q_emb_cache[k] for k in set(preproc._q_emb_cache) - before}
        print(f"=== {len(todo_all)} prompts built in {time.time() - t0:.0f}s, avg {n_chars / max(1, len(todo_all)):.0f} "
              f"chars; cache +{len(new)} ===", flush=True)
        if todo_all:
            ex_path = Path(args.out_dir) / f"example_prompt_spider_{args.split}.txt"
            ex_path.parent.mkdir(parents=True, exist_ok=True)
            ex_path.write_text(multi_generator.build_shared_prefix(preproc, items[todo_all[0]], k_shot=args.k_shot)[0]
                               + "\n\n" + multi_generator.SUFFIX_DC, encoding="utf-8")
        if args.emb_cache:
            old = pickle.load(open(args.emb_cache, "rb")) if Path(args.emb_cache).exists() else {}
            old.update(new)
            pickle.dump(old, open(args.emb_cache, "wb"))
            print(f"=== wrote {len(old)} query embeddings to {args.emb_cache} ===", flush=True)
        return

    from src.multi_vllm_pool import MultiVLLMPoolClient

    pool_client = MultiVLLMPoolClient(Path(args.endpoints), timeout=args.request_timeout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"cands_spider_{args.split}_s{shard_i}of{shard_n}.jsonl"
    done = set()
    if jsonl_path.exists():
        for line in open(jsonl_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["question_id"])
            except Exception:
                pass
    todo = [i for i in todo_all if i not in done]
    print(f"=== shard {shard_i}/{shard_n}: {len(todo_all)} items, {len(done)} done, {len(todo)} to run -> {jsonl_path} ===",
          flush=True)
    preproc.prewarm_queries([items[i]["question"] for i in todo])

    lock = threading.Lock()
    t0, n_new, n_skipped = time.time(), 0, 0

    def run_one(qi):
        if args.deadline_min and (time.time() - t_start) / 60 > args.deadline_min:
            return None
        return multi_generator.generate_7_candidates_v2_for_item(
            q_idx=qi, item=items[qi], preproc=preproc, pool=pool_client, db_dir=Path(args.db_dir),
            k_shot=args.k_shot, think_max_tokens=args.think_max_tokens,
        )

    with open(jsonl_path, "a", encoding="utf-8") as jf, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, qi): qi for qi in todo}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:
                print(f"[error] q{futs[fut]}: {type(e).__name__}: {e}", flush=True)
                continue
            with lock:
                if rec is None:
                    n_skipped += 1
                    continue
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jf.flush()
                n_new += 1
                if n_new % 10 == 0 or n_new == len(todo):
                    el = time.time() - t0
                    print(f"[spider_{args.split}] {len(done) + n_new}/{len(todo_all)} (+{n_new} in {el:.0f}s, "
                          f"{el / n_new:.1f}s/q)", flush=True)
    print(f"=== finished: +{n_new}, skipped by deadline {n_skipped}; total {time.time() - t_start:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
