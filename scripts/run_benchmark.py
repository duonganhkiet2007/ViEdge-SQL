#!/usr/bin/env python3
"""
Master Benchmark Runner for DAIL-SQL-Vi on ViText2SQL (Dev 954 & Test 1,908).
Supports:
- Local vLLM OpenAI-compatible server (e.g., Qwen3-4B-AWQ / Qwen3.5-4B)
- Google Gemini API 10-key pool (`gemini-3.1-flash-lite-preview`)
- All 6 DAIL-SQL ablation modes (M0..M5) with persistent SQLite caching & resume.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT_PROJECT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
sys.path.insert(0, str(ROOT_PROJECT))

from sentence_transformers import SentenceTransformer

from src.dail_pipeline import DAILSQLViPipeline
from src.evaluator import ViText2SQLEvaluator
from src.llm_clients import GeminiKeyPoolClient, LocalVLLMClient, PersistentResponseCache
from src.postprocess import normalize_sql_for_vitext2sql
from src.schema_linking import VietnameseSchemaLinker
from src.value_retrieval import CrossLingualValueRetriever

ALL_MODES = [
    "M0_basic_0shot",
    "M1_cr_0shot",
    "M2_cr_sl_0shot",
    "M3_cr_sl_vr_0shot",
    "M4_dail_qmask_5shot",
    "M5_dail_full_5shot",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["vllm", "gemini"], required=True)
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:18000")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--env-file", type=str, default=str(ROOT_PROJECT / ".env"))
    parser.add_argument("--splits", type=str, default="dev,test")
    parser.add_argument("--modes", type=str, default=",".join(ALL_MODES))
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--embed-device", type=str, default="cpu")
    parser.add_argument("--pre-sql-dir", type=str, default="")
    parser.add_argument("--out-tag", type=str, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing")
    args = parser.parse_args()

    processed_dir = ROOT_PROJECT / "data" / "processed"
    results_dir = ROOT_PROJECT / "results" / args.out_tag
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading ViText2SQL processed data from {processed_dir} ===", flush=True)
    tables_by_id = {
        x["db_id"]: x for x in json.load(open(processed_dir / "tables.json", encoding="utf-8"))
    }
    train_items = json.load(open(processed_dir / "train.json", encoding="utf-8"))

    print(f"=== Loading multilingual encoder (intfloat/multilingual-e5-base on {args.embed_device}) ===", flush=True)
    embedder = SentenceTransformer("intfloat/multilingual-e5-base", device=args.embed_device)

    print("=== Initializing Cross-Lingual Value Retriever & Vietnamese Schema Linker ===", flush=True)
    value_retriever = CrossLingualValueRetriever(
        processed_dir=processed_dir,
        tables_by_id=tables_by_id,
        train_items=train_items,
        embedder=embedder,
    )
    schema_linker = VietnameseSchemaLinker(tables_by_id=tables_by_id, embedder=embedder)
    # Share query embedding cache between schema linker and value retriever
    value_retriever._q_emb_cache = schema_linker._q_emb_cache
    value_retriever._q_emb_cache = schema_linker._q_emb_cache

    print("=== Indexing 6,831 Train Masked Questions & SQL Skeletons for DAIL Selection ===", flush=True)
    t_idx0 = time.time()
    pipeline = DAILSQLViPipeline(
        tables_by_id=tables_by_id,
        train_items=train_items,
        schema_linker=schema_linker,
        value_retriever=value_retriever,
        embedder=embedder,
        skeleton_threshold=0.85,
    )
    print(f"=== Train index ready in {time.time() - t_idx0:.1f}s ===", flush=True)

    evaluator = ViText2SQLEvaluator(processed_dir=processed_dir)
    cache = PersistentResponseCache(ROOT_PROJECT / "results" / "llm_cache.sqlite")

    if args.backend == "vllm":
        client = LocalVLLMClient(base_url=args.vllm_url, model_name=args.model, cache=cache)
    else:
        client = GeminiKeyPoolClient(env_file=Path(args.env_file), model_name=args.model, cache=cache)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    all_summaries = {}
    summary_master_file = results_dir / "master_summary.json"
    if summary_master_file.exists():
        all_summaries = json.load(open(summary_master_file, encoding="utf-8"))

    for split in splits:
        items = json.load(open(processed_dir / f"{split}.json", encoding="utf-8"))
        if args.limit > 0:
            items = items[: args.limit]
        print(f"=== Pre-encoding {len(items)} {split} questions in batch ===", flush=True)
        schema_linker.prewarm_queries([it["question"] for it in items])
        schema_linker.prewarm_queries([it["question"] for it in items])

        # Track M4 predictions in memory or from disk for M5 Pre-SQL
        pre_sql_map = {}
        pre_dir = Path(args.pre_sql_dir) if args.pre_sql_dir else results_dir
        m4_pred_file = pre_dir / f"preds_{split}_M4_dail_qmask_5shot.sql"
        if m4_pred_file.exists():
            with open(m4_pred_file, encoding="utf-8") as f:
                lines = [l.rstrip("\n").split("\t")[0] for l in f]
            if len(lines) >= len(items):
                pre_sql_map = {i: lines[i] for i in range(len(items))}

        for mode in modes:
            print(f"\n=======================================================", flush=True)
            print(f"RUNNING: tag={args.out_tag} | split={split} ({len(items)}) | mode={mode}", flush=True)
            print(f"=======================================================", flush=True)

            if mode == "M5_dail_full_5shot" and not pre_sql_map:
                raise RuntimeError(
                    f"Mode M5_dail_full_5shot requires Pre-SQL from M4_dail_qmask_5shot (missing {m4_pred_file})!"
                )

            t0 = time.time()
            prompts = []
            for i, item in enumerate(items):
                p_sql = pre_sql_map.get(i) if mode == "M5_dail_full_5shot" else None
                prompts.append(pipeline.build_prompt(item, mode=mode, k_shot=args.k_shot, pre_sql=p_sql))

            raw_responses = client.complete_batch(
                prompts, max_workers=args.workers, desc=f"{split}:{mode}"
            )
            pred_sqls = [
                normalize_sql_for_vitext2sql(raw, tables_by_id[item["db_id"]])
                for raw, item in zip(raw_responses, items)
            ]

            if mode == "M4_dail_qmask_5shot":
                pre_sql_map = {i: pred_sqls[i] for i in range(len(pred_sqls))}

            # Save .sql predictions
            pred_path = results_dir / f"preds_{split}_{mode}.sql"
            with open(pred_path, "w", encoding="utf-8") as f:
                for ps, it in zip(pred_sqls, items):
                    f.write(f"{ps}\t{it['db_id']}\n")

            # Evaluate EM + EX
            eval_res = evaluator.evaluate_predictions(items, pred_sqls)
            elapsed = round(time.time() - t0, 1)
            eval_res["meta"] = {
                "out_tag": args.out_tag,
                "backend": args.backend,
                "model": args.model,
                "split": split,
                "mode": mode,
                "k_shot": args.k_shot,
                "num_items": len(items),
                "elapsed_sec": elapsed,
            }

            with open(results_dir / f"summary_{split}_{mode}.json", "w", encoding="utf-8") as f:
                json.dump(
                    {"meta": eval_res["meta"], "summary": eval_res["summary"]},
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            with open(results_dir / f"details_{split}_{mode}.json", "w", encoding="utf-8") as f:
                json.dump(eval_res["details"], f, ensure_ascii=False, indent=2)

            s_all = eval_res["summary"]["all"]
            print(
                f"DONE [{split} | {mode}] ({elapsed}s) -> "
                f"EM = {s_all['EM']:.2f}% ({s_all['em_count']}/{s_all['count']}) | "
                f"EX = {s_all['EX']:.2f}% ({s_all['ex_count']}/{s_all['count']}) | "
                f"ValidSQL = {s_all['ValidSQL']:.2f}%",
                flush=True,
            )
            for lv in ["easy", "medium", "hard", "extra"]:
                slv = eval_res["summary"][lv]
                print(
                    f"   {lv:6s} (n={slv['count']:4d}): EM={slv['EM']:6.2f}% | EX={slv['EX']:6.2f}%",
                    flush=True,
                )

            all_summaries.setdefault(split, {})[mode] = {
                "meta": eval_res["meta"],
                "summary": eval_res["summary"],
            }
            with open(summary_master_file, "w", encoding="utf-8") as f:
                json.dump(all_summaries, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
