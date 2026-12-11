#!/usr/bin/env python3
"""
Phase 2.4 Runner: 3-Stage Hybrid Execution-Guided Pairwise Selector (Qwen3.5-9B / vLLM).
Reads generator candidate JSONL (v1 or v2), runs Stage 1 -> Stage 2 -> Stage 3,
checkpoints to outputs/selector_<split>_results.jsonl, and prints full evaluation report.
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
from src.multi_vllm_pool import MultiVLLMPoolClient
from src.selector import select_best_sql_for_record, select_best_sql_v3_for_record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", type=str, default=str(ROOT_PROJECT / "outputs" / "generator_v2_candidates.jsonl"))
    ap.add_argument("--out-jsonl", type=str, default=str(ROOT_PROJECT / "outputs" / "selector_dev_results.jsonl"))
    ap.add_argument("--endpoints", type=str, default=str(ROOT_PROJECT / "kaggle_run" / "endpoints.json"))
    ap.add_argument("--exclude", type=str, default="kaggle_1")
    ap.add_argument("--data-dir", type=str, default=str(ROOT_PROJECT / "data" / "processed"))
    ap.add_argument("--split", type=str, default="dev")
    ap.add_argument("--mode", type=str, default="v3", choices=["v3", "v2"])
    ap.add_argument("--margin-threshold", type=float, default=1.0)
    ap.add_argument("--gate-threshold", type=float, default=4.0)
    ap.add_argument("--top-k-clusters", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--judge-weight", type=float, default=0.75)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--embed-device", type=str, default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-tag", type=str, default="qwen3_5_9b_selector_v2")
    args = ap.parse_args()

    pdir = Path(args.data_dir)
    out_dir = ROOT_PROJECT / "results" / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    pool = MultiVLLMPoolClient(Path(args.endpoints), exclude_names=exclude)
    print(f"=== Active Kaggle Pool: {[e['name'] for e in pool.get_alive()]} ===", flush=True)

    tables_by_id = {x["db_id"]: x for x in json.load(open(pdir / "tables.json", encoding="utf-8"))}
    train_items = json.load(open(pdir / "train.json", encoding="utf-8"))
    items = json.load(open(pdir / f"{args.split}.json", encoding="utf-8"))

    # Load generator candidate records
    gen_records = {}
    with open(args.input_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            gen_records[int(r["question_id"])] = r
    qids = sorted(gen_records.keys())
    if args.limit > 0:
        qids = qids[: args.limit]
    sub_items = [items[i] for i in qids]
    print(f"=== Loaded {len(qids)} generator records from {args.input_jsonl} ===", flush=True)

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
    preproc.prewarm_queries([items[i]["question"] for i in qids])

    # Instant resume if out_jsonl exists
    done_sel = {}
    if out_jsonl.exists():
        with open(out_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if int(r["question_id"]) in gen_records:
                        done_sel[int(r["question_id"])] = r
                except Exception:
                    pass
        print(f"=== Resuming selector: {len(done_sel)}/{len(qids)} already in {out_jsonl} ===", flush=True)

    todo_qids = [qi for qi in qids if qi not in done_sel]
    write_lock = threading.Lock()
    t0 = time.time()
    completed = 0
    judge_triggered_now = 0

    if todo_qids:
        with open(out_jsonl, "a", encoding="utf-8") as jf:
            def _run_one(qi):
                if args.mode == "v3":
                    return select_best_sql_v3_for_record(
                        rec=gen_records[qi],
                        preproc=preproc,
                        pool=pool,
                        db_dir=pdir / "database",
                        margin_threshold=args.margin_threshold,
                    )
                return select_best_sql_for_record(
                    rec=gen_records[qi],
                    preproc=preproc,
                    pool=pool,
                    db_dir=pdir / "database",
                    gate_threshold=args.gate_threshold,
                    top_k_clusters=args.top_k_clusters,
                    judge_max_tokens=args.max_tokens,
                    judge_enable_thinking=args.enable_thinking,
                    judge_weight=args.judge_weight,
                )

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_run_one, qi): qi for qi in todo_qids}
                for fut in as_completed(futs):
                    qi = futs[fut]
                    srec = fut.result()
                    with write_lock:
                        done_sel[qi] = srec
                        jf.write(json.dumps(srec, ensure_ascii=False) + "\n")
                        jf.flush()
                        completed += 1
                        if srec["used_judge"]:
                            judge_triggered_now += 1
                        if completed % 50 == 0 or completed == len(todo_qids):
                            el = time.time() - t0
                            print(
                                f"[{args.split}:selector] {len(done_sel)}/{len(qids)} "
                                f"(+{completed} in {el:.1f}s, judged={judge_triggered_now})",
                                flush=True,
                            )

    # Evaluate Selector vs Maj@K vs Oracle
    sel_records = [done_sel[qi] for qi in qids]
    sel_preds = [r["selected_sql"] for r in sel_records]
    maj_preds = [r["maj_selected_sql"] for r in sel_records]

    evaluator = ViText2SQLEvaluator(processed_dir=pdir)
    ev_sel = evaluator.evaluate_predictions(sub_items, sel_preds)
    ev_maj = evaluator.evaluate_predictions(sub_items, maj_preds)

    # Rewrite out_jsonl with `is_ex_correct` populated cleanly
    with open(out_jsonl, "w", encoding="utf-8") as jf:
        for srec, det in zip(sel_records, ev_sel["details"]):
            srec["is_ex_correct"] = bool(det["ex"])
            srec["is_em_correct"] = bool(det["em"])
            jf.write(json.dumps(srec, ensure_ascii=False) + "\n")

    # Compute Oracle across all candidates in input_jsonl
    branch_ids = [c["branch_id"] for c in gen_records[qids[0]]["candidates"]]
    branch_ex = {}
    for bid in branch_ids:
        bpreds = [next(c["refined_sql"] for c in gen_records[qi]["candidates"] if c["branch_id"] == bid) for qi in qids]
        branch_ex[bid] = [d["ex"] for d in evaluator.evaluate_predictions(sub_items, bpreds)["details"]]
    oracle_hits = sum(1 for i in range(len(qids)) if any(branch_ex[b][i] for b in branch_ids))

    n = len(qids)
    oracle_ex = round(oracle_hits / n * 100, 2)
    maj_ex = ev_maj["summary"]["all"]["EX"]
    sel_ex = ev_sel["summary"]["all"]["EX"]
    sel_em = ev_sel["summary"]["all"]["EM"]
    gain_vs_maj = round(sel_ex - maj_ex, 2)
    gap = oracle_ex - maj_ex
    gap_recovery = round((sel_ex - maj_ex) / gap * 100, 2) if gap > 1e-6 else 0.0

    judged = [r for r in sel_records if r["used_judge"]]
    skipped = [r for r in sel_records if not r["used_judge"]]
    skip_rate = round(len(skipped) / n * 100, 2)
    judge_rate = round(len(judged) / n * 100, 2)
    avg_calls = round(sum(r["num_judge_calls"] for r in sel_records) / n, 3)
    avg_lat = round(sum(r["latency_s"] for r in sel_records) / n, 3)
    parse_errs = sum(r.get("parse_errors", 0) for r in judged)

    # Judge-subset comparison
    judge_fixed = sum(
        1 for srec, d_sel, d_maj in zip(sel_records, ev_sel["details"], ev_maj["details"])
        if srec["used_judge"] and d_sel["ex"] and not d_maj["ex"]
    )
    judge_broken = sum(
        1 for srec, d_sel, d_maj in zip(sel_records, ev_sel["details"], ev_maj["details"])
        if srec["used_judge"] and not d_sel["ex"] and d_maj["ex"]
    )

    with open(out_dir / f"preds_{args.split}_selector.sql", "w", encoding="utf-8") as f:
        for ps, it in zip(sel_preds, sub_items):
            f.write(f"{ps}\t{it['db_id']}\n")

    summary = {
        "meta": {
            "out_tag": args.out_tag,
            "split": args.split,
            "input_jsonl": args.input_jsonl,
            "gate_threshold": args.gate_threshold,
            "top_k_clusters": args.top_k_clusters,
            "max_tokens": args.max_tokens,
            "num_items": n,
        },
        "selector_ex": sel_ex,
        "selector_em": sel_em,
        "selector_valid": ev_sel["summary"]["all"]["ValidSQL"],
        "maj_ex": maj_ex,
        "maj_em": ev_maj["summary"]["all"]["EM"],
        "oracle_ex": oracle_ex,
        "gain_vs_maj": gain_vs_maj,
        "gap_recovery_pct": gap_recovery,
        "fast_path_skip_rate_pct": skip_rate,
        "judge_trigger_rate_pct": judge_rate,
        "judge_triggered_count": len(judged),
        "judge_fixed": judge_fixed,
        "judge_broken": judge_broken,
        "judge_parse_errors": parse_errs,
        "avg_judge_calls_per_q": avg_calls,
        "avg_latency_s": avg_lat,
        "by_level": {lv: ev_sel["summary"][lv] for lv in ("easy", "medium", "hard", "extra") if lv in ev_sel["summary"]},
    }
    json.dump(summary, open(out_dir / f"summary_{args.split}_selector.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\n" + "=" * 100, flush=True)
    print(
        f"3-STAGE SELECTOR REPORT ({args.split.upper()}, n={n}) | "
        f"Selector EX = {sel_ex:.2f}% | EM = {sel_em:.2f}% | Valid = {ev_sel['summary']['all']['ValidSQL']:.2f}%",
        flush=True,
    )
    print(
        f"Maj@K EX = {maj_ex:.2f}% | Oracle EX = {oracle_ex:.2f}% | "
        f"Gain = {gain_vs_maj:+.2f}% | Gap Recovery = {gap_recovery:.1f}%",
        flush=True,
    )
    print(
        f"Fast-Path Skip = {skip_rate:.1f}% ({len(skipped)}/{n}) | Judge Trigger = {judge_rate:.1f}% ({len(judged)}/{n}) | "
        f"Fixed = +{judge_fixed}, Broken = -{judge_broken} | ParseErr = {parse_errs}",
        flush=True,
    )
    print(f"Avg Judge Calls = {avg_calls:.2f}/q | Avg Latency = {avg_lat:.2f}s/q", flush=True)
    print("-" * 100, flush=True)
    for lv in ("easy", "medium", "hard", "extra"):
        if lv in ev_sel["summary"]:
            s = ev_sel["summary"][lv]
            sm = ev_maj["summary"][lv]
            print(
                f"  {lv:6s} (n={s['count']:3d}): Selector EX={s['EX']:6.2f}% (Maj={sm['EX']:6.2f}%, {s['EX']-sm['EX']:+.2f}%) | EM={s['EM']:6.2f}%",
                flush=True,
            )
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
