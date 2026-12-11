#!/usr/bin/env python3
"""
ViEdge-SQL (Phong, dail_sql_vi @ 2f4768b, 7-candidate v2 + Self-Refine D + weighted Maj@7) on BIRD dev.

Changes vs the ViText2SQL runner, all switched on here (the src/ defaults keep the original behaviour):
  - SQL post-processing in "bird" mode: no Spider-EM rewriting (it breaks identifiers like `Free Meal Count (K-12)`).
  - Execution timeout 30 s (as in the official BIRD evaluation) for candidate execution / clustering / refine.
  - M-Schema prints identifiers that are not plain [A-Za-z0-9_] in backticks; column descriptions come from
    BIRD database_description/*.csv; the question's evidence is added to the prompt as an [Evidence] block
    (--no-evidence to drop it).
  - Few-shot pool: MultiSpider train (8659) in the question language (pool_en / pool_vi), db_id "spider__*".

Two phases (on Kaggle: phase A on GPU before vLLM starts, phase B with the embedder on CPU):
  --build-only : build M-Schema meta / column / value / train indices into --idx-dir and pre-encode every
                 query text the run will need (questions, masked questions, value n-grams) into --emb-cache.
  default      : generate 7 candidates per question via the vLLM endpoints, refine, vote; JSONL out, resumable.
"""
import argparse
import json
import os
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import multi_generator  # noqa: E402
from src.mschema_preproc import MSchemaPreprocessor  # noqa: E402
from src.postprocess import set_sql_normalize_mode  # noqa: E402

SETS = {"dev_en": "en", "en300": "en", "vi300": "vi"}


class HashEmbedder:
    """Stand-in for BGE-M3 in offline tests (--embed-model dummy:hash). Never use for a real run."""

    def encode(self, texts, normalize_embeddings=True, batch_size=0, show_progress_bar=False):
        import hashlib

        import numpy as np

        out = []
        for t in texts:
            v = np.frombuffer(hashlib.sha256(t.encode()).digest() * 2, dtype=np.uint8).astype(np.float32) - 128
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


def load_items(data_dir: Path, name: str, no_evidence: bool):
    items = json.load(open(data_dir / f"{name}.json", encoding="utf-8"))
    if no_evidence:
        items = [dict(x, evidence="") for x in items]
    return items


def make_preproc(args, data_dir: Path, pool_lang: str, embedder):
    tables = json.load(open(data_dir / f"tables_{pool_lang}.json", encoding="utf-8"))
    tables_by_id = {t["db_id"]: t for t in tables}
    bird_ids = {t["db_id"] for t in tables if not t["db_id"].startswith("spider__")}
    raw_desc = json.load(open(data_dir / "col_desc.json", encoding="utf-8"))
    col_desc_map = {db: {(t.lower(), c.lower()): d for t, c, d in rows} for db, rows in raw_desc.items()}
    pool = json.load(open(data_dir / f"pool_{pool_lang}.json", encoding="utf-8"))
    return MSchemaPreprocessor(
        processed_dir=data_dir,
        tables_by_id=tables_by_id,
        train_items=pool,
        embedder=embedder,
        v3_mode=True,
        db_dir=Path(args.db_dir),
        idx_dir=Path(args.idx_dir),
        col_desc_map=col_desc_map,
        quote_identifiers=True,
        index_db_ids=bird_ids,
        train_index_file=f"bge_m3_train_dail_index_{pool_lang}.pkl",
    )


def load_emb_cache(preproc, path: str):
    if path and Path(path).exists():
        with open(path, "rb") as f:
            cache = pickle.load(f)
        preproc._q_emb_cache.update(cache)
        print(f"=== Loaded {len(cache)} cached query embeddings from {path} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--db-dir", default="/data/work/kietda/local/NCKH/data/BIRD_dev/dev_20240627/dev_databases")
    ap.add_argument("--idx-dir", default=str(ROOT / "indices"))
    ap.add_argument("--sets", default="dev_en", help="comma list of dev_en, en300, vi300")
    ap.add_argument("--endpoints", default=str(ROOT / "endpoints.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--tag", default="", help="suffix of the output file names")
    ap.add_argument("--k-shot", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--think-max-tokens", type=int, default=1536)
    ap.add_argument("--request-timeout", type=int, default=900)
    ap.add_argument("--exec-timeout", type=float, default=30.0)
    ap.add_argument("--embed-model", default="BAAI/bge-m3")
    ap.add_argument("--embed-device", default="cpu")
    ap.add_argument("--emb-cache", default="", help="pickle of {text: embedding}; written by --build-only")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--no-evidence", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: keep items whose index %% n == i")
    ap.add_argument("--deadline-min", type=float, default=0, help="stop starting new questions after N minutes")
    args = ap.parse_args()

    t_start = time.time()
    set_sql_normalize_mode("bird")
    multi_generator.EXEC_TIMEOUT_S = args.exec_timeout
    data_dir = Path(args.data_dir)
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    for s in sets:
        if s not in SETS:
            sys.exit(f"unknown set {s}")
    shard_i, shard_n = (int(x) for x in args.shard.split("/"))

    print(f"=== Loading {args.embed_model} on {args.embed_device} ===", flush=True)
    if args.embed_model == "dummy:hash":  # offline plumbing tests only: deterministic random vectors
        embedder = HashEmbedder()
    else:
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(args.embed_model, device=args.embed_device)
        if args.embed_device.startswith("cuda"):
            embedder.half()

    pool_client = None
    if not args.build_only:
        from src.multi_vllm_pool import MultiVLLMPoolClient

        pool_client = MultiVLLMPoolClient(Path(args.endpoints), timeout=args.request_timeout)

    new_embs = {}
    for pool_lang in sorted({SETS[s] for s in sets}):
        t0 = time.time()
        preproc = make_preproc(args, data_dir, pool_lang, embedder)
        print(f"=== [{pool_lang}] indices ready in {time.time() - t0:.0f}s ({args.idx_dir}) ===", flush=True)
        load_emb_cache(preproc, args.emb_cache)

        for set_name in [s for s in sets if SETS[s] == pool_lang]:
            items = load_items(data_dir, set_name, args.no_evidence)
            if args.limit > 0:
                items = items[: args.limit]
            todo_all = [i for i in range(len(items)) if i % shard_n == shard_i]

            if args.build_only:
                # Build every prompt once: this encodes all query texts (question, masked question, value n-grams).
                t0 = time.time()
                before = set(preproc._q_emb_cache)
                preproc.prewarm_queries([items[i]["question"] for i in todo_all])
                preproc.prewarm_queries([preproc._quick_mask_question(items[i]["db_id"], items[i]["question"]) for i in todo_all])
                n_chars = 0
                for i in todo_all:
                    p, _, _ = multi_generator.build_shared_prefix(preproc, items[i], k_shot=args.k_shot)
                    n_chars += len(p)
                for k in set(preproc._q_emb_cache) - before:
                    new_embs[k] = preproc._q_emb_cache[k]
                print(f"=== [{set_name}] {len(todo_all)} prompts built in {time.time() - t0:.0f}s, "
                      f"avg {n_chars / max(1, len(todo_all)):.0f} chars; cache +{len(new_embs)} ===", flush=True)
                if set_name in ("dev_en", "vi300") and todo_all:
                    ex_path = Path(args.out_dir) / f"example_prompt_{set_name}.txt"
                    ex_path.parent.mkdir(parents=True, exist_ok=True)
                    ex_path.write_text(multi_generator.build_shared_prefix(preproc, items[todo_all[0]], k_shot=args.k_shot)[0]
                                       + "\n\n" + multi_generator.SUFFIX_DC, encoding="utf-8")
                continue

            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = (args.tag and f"_{args.tag}") + ("_noevid" if args.no_evidence else "")
            jsonl_path = out_dir / f"cands_{set_name}{tag}_s{shard_i}of{shard_n}.jsonl"
            done = set()
            if jsonl_path.exists():
                for line in open(jsonl_path, encoding="utf-8"):
                    try:
                        done.add(json.loads(line)["question_id"])
                    except Exception:
                        pass
            todo = [i for i in todo_all if i not in done]
            print(f"=== [{set_name}] shard {shard_i}/{shard_n}: {len(todo_all)} items, {len(done)} done, "
                  f"{len(todo)} to run -> {jsonl_path} ===", flush=True)
            preproc.prewarm_queries([items[i]["question"] for i in todo])

            lock = threading.Lock()
            t0, n_new, n_skipped = time.time(), 0, 0

            def run_one(qi):
                if args.deadline_min and (time.time() - t_start) / 60 > args.deadline_min:
                    return None
                rec = multi_generator.generate_7_candidates_v2_for_item(
                    q_idx=qi,
                    item=items[qi],
                    preproc=preproc,
                    pool=pool_client,
                    db_dir=Path(args.db_dir),
                    k_shot=args.k_shot,
                    think_max_tokens=args.think_max_tokens,
                )
                rec["bird_question_id"] = items[qi]["question_id"]
                rec["difficulty"] = items[qi]["difficulty"]
                rec["evidence"] = items[qi]["evidence"]
                return rec

            with open(jsonl_path, "a", encoding="utf-8") as jf, ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(run_one, qi): qi for qi in todo}
                for fut in as_completed(futs):
                    try:
                        rec = fut.result()
                    except Exception as e:  # one failing question must not kill a 10-hour run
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
                            print(f"[{set_name}] {len(done) + n_new}/{len(todo_all)} (+{n_new} in {el:.0f}s, "
                                  f"{el / n_new:.1f}s/q)", flush=True)
            print(f"=== [{set_name}] finished: +{n_new}, skipped by deadline {n_skipped} ===", flush=True)

    if args.build_only and args.emb_cache:
        old = {}
        if Path(args.emb_cache).exists():
            old = pickle.load(open(args.emb_cache, "rb"))
        old.update(new_embs)
        with open(args.emb_cache, "wb") as f:
            pickle.dump(old, f)
        print(f"=== wrote {len(old)} query embeddings to {args.emb_cache} ===", flush=True)
    print(f"total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
