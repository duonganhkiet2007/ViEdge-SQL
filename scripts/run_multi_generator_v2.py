#!/usr/bin/env python3
"""
Phase 2.3 v2 Runner: 1-Wave 7-Candidate Multi-Generator (100% Shared Prefix, Slot 7 = CTE-First)
+ Execution-Guided Self-Refine D + Weighted Majority Voting (Maj@7).
- Supports `--reuse-v1-jsonl` to reuse already-generated v1 slots
  (dc_sample -> dc_sample_1, qp_greedy, qp_sample_1, pot_sample) and only run the 3 new slots
  (dc_greedy, dc_sample_2, cte_prefix).
- Checkpoints every completed question to outputs/generator_v2_candidates.jsonl (instant resume).
- Saves separate predictions & evaluation summaries for EVERY branch + Weighted Maj@7.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT_PROJECT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
sys.path.insert(0, str(ROOT_PROJECT))

from sentence_transformers import SentenceTransformer

from src.evaluator import ViText2SQLEvaluator
from src.mschema_preproc import MSchemaPreprocessor
from src.multi_generator import BRANCH_ORDER_V2, generate_7_candidates_v2_for_item
from src.multi_vllm_pool import MultiVLLMPoolClient

V1_TO_V2_REUSE_MAP = {
    "dc_greedy": "dc_greedy",
    "dc_sample": "dc_sample_1",
    "dc_sample_1": "dc_sample_1",
    "dc_sample_2": "dc_sample_2",
    "qp_greedy": "qp_greedy",
    "qp_sample_1": "qp_sample_1",
    "pot_sample": "pot_sample",
    "pot_sample_2": "pot_sample_2",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", type=str, default=str(ROOT_PROJECT / "kaggle_run" / "endpoints.json"))
    ap.add_argument("--exclude", type=str, default="", help="Comma-separated endpoint names to skip")
    ap.add_argument("--data-dir", type=str, default=str(ROOT_PROJECT / "data" / "processed"))
    ap.add_argument("--split", type=str, default="dev")
    ap.add_argument("--k-shot", type=int, default=3)
    ap.add_argument("--workers", type=int, default=9, help="Concurrent questions across alive Kaggle pool")
    ap.add_argument("--think-max-tokens", type=int, default=1536, help="max_tokens for thinking branches (dc_*, qp_*)")
    ap.add_argument("--embed-device", type=str, default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke test")
    ap.add_argument("--out-tag", type=str, default="qwen3_5_9b_multi_gen_v2")
    ap.add_argument("--jsonl-name", type=str, default="", help="Override output jsonl filename in outputs/")
    ap.add_argument(
        "--reuse-v1-jsonl",
        type=str,
        default="",
        help="Optional v1 candidates JSONL to reuse dc_sample_1, qp_greedy, qp_sample_1, pot_sample",
    )
    args = ap.parse_args()

    pdir = Path(args.data_dir)
    out_dir = ROOT_PROJECT / "results" / args.out_tag
    jsonl_dir = ROOT_PROJECT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    if args.jsonl_name:
        jsonl_path = jsonl_dir / args.jsonl_name
    elif args.split == "dev":
        jsonl_path = jsonl_dir / "generator_v2_candidates.jsonl"
    else:
        jsonl_path = jsonl_dir / f"generator_v2_{args.split}_candidates.jsonl"

    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    pool = MultiVLLMPoolClient(Path(args.endpoints), exclude_names=exclude)
    print(f"=== Active Kaggle Pool: {[e['name'] for e in pool.get_alive()]} ===", flush=True)

    tables_by_id = {x["db_id"]: x for x in json.load(open(pdir / "tables.json", encoding="utf-8"))}
    train_items = json.load(open(pdir / "train.json", encoding="utf-8"))
    items = json.load(open(pdir / f"{args.split}.json", encoding="utf-8"))
    if args.limit > 0:
        items = items[: args.limit]

    # Load optional v1 candidates for reuse
    v1_reuse_by_qid = {}
    if args.reuse_v1_jsonl and Path(args.reuse_v1_jsonl).exists():
        with open(args.reuse_v1_jsonl, encoding="utf-8") as rf:
            for line in rf:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                qid = int(rec["question_id"])
                rmap = {}
                for c in rec.get("candidates", []):
                    v2_bid = V1_TO_V2_REUSE_MAP.get(c["branch_id"])
                    if v2_bid:
                        rmap[v2_bid] = c
                if rmap:
                    v1_reuse_by_qid[qid] = rmap
        print(f"=== Loaded v1 reuse cache for {len(v1_reuse_by_qid)} questions from {args.reuse_v1_jsonl} ===", flush=True)

    print(f"=== Loading BAAI/bge-m3 on {args.embed_device} ===", flush=True)
    embedder = SentenceTransformer("BAAI/bge-m3", device=args.embed_device)
    preproc = MSchemaPreprocessor(
        processed_dir=pdir,
        tables_by_id=tables_by_id,
        train_items=train_items,
        embedder=embedder,
        index_subdir="bge_m3_indices_v3",
        v3_mode=True,
    )
    print(f"=== Pre-encoding {len(items)} {args.split} questions ===", flush=True)
    preproc.prewarm_queries([it["question"] for it in items])
    preproc.prewarm_queries([preproc._quick_mask_question(it["db_id"], it["question"]) for it in items])

    # Load already completed v2 records (instant resume)
    done_records = {}
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec["question_id"] < len(items):
                        done_records[rec["question_id"]] = rec
                except Exception:
                    pass
        print(f"=== Resuming v2: {len(done_records)}/{len(items)} questions already in {jsonl_path} ===", flush=True)

    todo_ids = [i for i in range(len(items)) if i not in done_records]
    write_lock = threading.Lock()
    t0 = time.time()
    completed_now = 0

    if todo_ids:
        with open(jsonl_path, "a", encoding="utf-8") as jf:
            def _run_one(qi):
                return generate_7_candidates_v2_for_item(
                    q_idx=qi,
                    item=items[qi],
                    preproc=preproc,
                    pool=pool,
                    db_dir=pdir / "database",
                    k_shot=args.k_shot,
                    reuse_candidates=v1_reuse_by_qid.get(qi),
                    think_max_tokens=args.think_max_tokens,
                )

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_run_one, qi): qi for qi in todo_ids}
                for fut in as_completed(futs):
                    qi = futs[fut]
                    rec = fut.result()
                    with write_lock:
                        done_records[qi] = rec
                        jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        jf.flush()
                        completed_now += 1
                        if completed_now % 25 == 0 or completed_now == len(todo_ids):
                            el = time.time() - t0
                            print(
                                f"[{args.split}:multi7_v2] {len(done_records)}/{len(items)} "
                                f"(+{completed_now} in {el:.1f}s, {completed_now/max(0.1,el):.2f} q/s)",
                                flush=True,
                            )

    # Sort all records & evaluate each branch + Weighted Maj@7 + Oracle Pass@7
    records = [done_records[i] for i in range(len(items))]
    evaluator = ViText2SQLEvaluator(processed_dir=pdir)

    branch_eval_before = {}
    branch_eval_after = {}
    for bid in BRANCH_ORDER_V2:
        preds_before = [
            next(c["extracted_sql"] for c in r["candidates"] if c["branch_id"] == bid)
            for r in records
        ]
        preds_after = [
            next(c["refined_sql"] for c in r["candidates"] if c["branch_id"] == bid)
            for r in records
        ]
        ev_b = evaluator.evaluate_predictions(items, preds_before)
        ev_a = evaluator.evaluate_predictions(items, preds_after)
        branch_eval_before[bid] = ev_b
        branch_eval_after[bid] = ev_a

        with open(out_dir / f"preds_{args.split}_{bid}.sql", "w", encoding="utf-8") as f:
            for ps, it in zip(preds_after, items):
                f.write(f"{ps}\t{it['db_id']}\n")
        json.dump(
            {
                "meta": {"out_tag": args.out_tag, "split": args.split, "branch": bid, "num_items": len(items)},
                "summary_before_refine": ev_b["summary"],
                "summary": ev_a["summary"],
            },
            open(out_dir / f"summary_{args.split}_{bid}.json", "w", encoding="utf-8"),
            ensure_ascii=False,
            indent=2,
        )

    maj_preds = [r["maj_selected_sql"] for r in records]
    ev_maj = evaluator.evaluate_predictions(items, maj_preds)
    with open(out_dir / f"preds_{args.split}_maj7.sql", "w", encoding="utf-8") as f:
        for ps, it in zip(maj_preds, items):
            f.write(f"{ps}\t{it['db_id']}\n")
    json.dump(
        {"meta": {"out_tag": args.out_tag, "split": args.split, "branch": "maj7", "num_items": len(items)}, "summary": ev_maj["summary"]},
        open(out_dir / f"summary_{args.split}_maj7.json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )

    n = len(items)
    oracle_hits = 0
    unique_wins = {bid: 0 for bid in BRANCH_ORDER_V2}
    for i in range(n):
        wins = [bid for bid in BRANCH_ORDER_V2 if branch_eval_after[bid]["details"][i]["ex"]]
        if wins:
            oracle_hits += 1
        if len(wins) == 1:
            unique_wins[wins[0]] += 1

    branch_metrics = {}
    print("\n" + "=" * 112, flush=True)
    print(
        f"MULTI-GENERATOR V2 REPORT ({args.split.upper()}, n={n}) | "
        f"Oracle Pass@7 EX = {oracle_hits/n*100:.2f}% ({oracle_hits}/{n}) | "
        f"Weighted Maj@7 EX = {ev_maj['summary']['all']['EX']:.2f}% ({ev_maj['summary']['all']['ex_count']}/{n}) | "
        f"EM = {ev_maj['summary']['all']['EM']:.2f}%",
        flush=True,
    )
    print("=" * 112, flush=True)
    print(f"{'Branch':14s} | {'EX(pre)':8s} | {'EX(post)':8s} | {'EM(post)':8s} | {'Valid':7s} | {'UniqWin':7s} | {'HardErr':7s} | {'SoftEmp':7s} | {'AvgLat':7s} | {'AvgCTok':7s}", flush=True)
    print("-" * 112, flush=True)
    for bid in BRANCH_ORDER_V2:
        sb = branch_eval_before[bid]["summary"]["all"]
        sa = branch_eval_after[bid]["summary"]["all"]
        cands = [next(c for c in r["candidates"] if c["branch_id"] == bid) for r in records]
        hard_err = sum(1 for c in cands if c["exec_status"] in ("HARD_ERROR", "TIMEOUT"))
        soft_emp = sum(1 for c in cands if c["exec_status"] == "SOFT_EMPTY")
        avg_lat = sum(c.get("gen_latency_s", 0.0) for c in cands) / n
        avg_ctok = sum(c.get("completion_tokens", 0) for c in cands) / n
        branch_metrics[bid] = {
            "ex_before_refine": sb["EX"],
            "ex_after_refine": sa["EX"],
            "em_after_refine": sa["EM"],
            "valid_sql": sa["ValidSQL"],
            "unique_wins": unique_wins[bid],
            "hard_error_rate": round(hard_err / n * 100, 2),
            "soft_empty_rate": round(soft_emp / n * 100, 2),
            "avg_latency_s": round(avg_lat, 2),
            "avg_completion_tokens": round(avg_ctok, 1),
        }
        print(
            f"{bid:14s} | {sb['EX']:7.2f}% | {sa['EX']:7.2f}% | {sa['EM']:7.2f}% | {sa['ValidSQL']:6.2f}% | "
            f"{unique_wins[bid]:7d} | {hard_err/n*100:6.2f}% | {soft_emp/n*100:6.2f}% | {avg_lat:6.2f}s | {avg_ctok:7.1f}",
            flush=True,
        )

    metrics = {
        "split": args.split,
        "num_items": n,
        "oracle_pass_at_7_ex": round(oracle_hits / n * 100, 2),
        "oracle_pass_at_7_count": oracle_hits,
        "maj_at_7_ex": ev_maj["summary"]["all"]["EX"],
        "maj_at_7_em": ev_maj["summary"]["all"]["EM"],
        "maj_at_7_valid": ev_maj["summary"]["all"]["ValidSQL"],
        "maj_at_7_by_level": {
            lv: ev_maj["summary"][lv] for lv in ("easy", "medium", "hard", "extra") if lv in ev_maj["summary"]
        },
        "branches": branch_metrics,
    }
    json.dump(metrics, open(out_dir / f"metrics_{args.split}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n=== Saved JSONL: {jsonl_path} & metrics: {out_dir / f'metrics_{args.split}.json'} ===", flush=True)


if __name__ == "__main__":
    main()
