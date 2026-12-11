#!/usr/bin/env python3
"""
Benchmark Runner for the New 5-Step M-Schema + BGE-M3 + 2-Channel Value Grounding Pipeline (Option 2):
- Mode P1_mschema_0shot     : New Preprocessing + Adaptive M-Schema (0-shot) -> also produces 9B's own Pre-SQL!
- Mode P2_mschema_dail_5shot: New Preprocessing + Adaptive M-Schema + BGE-M3 5-shot DAIL Selection (using P1 as Pre-SQL!)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT_PROJECT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
sys.path.insert(0, str(ROOT_PROJECT))

from sentence_transformers import SentenceTransformer

from src.evaluator import ViText2SQLEvaluator
from src.llm_clients import LocalVLLMClient, PersistentResponseCache, STRICT_VLLM_SYSTEM_PROMPT
from src.mschema_preproc import MSchemaPreprocessor
from src.postprocess import normalize_sql_for_vitext2sql


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-url", type=str, default="http://127.0.0.1:18001")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--model", type=str, default="qwen3.5-9b")
    ap.add_argument("--splits", type=str, default="dev,test")
    ap.add_argument("--modes", type=str, default="P1_mschema_0shot,P2_mschema_dail_5shot")
    ap.add_argument("--k-shot", type=int, default=5)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--embed-device", type=str, default="cpu")
    ap.add_argument("--out-tag", type=str, default="qwen3_5_9b_mschema_v2")
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--index-subdir", type=str, default="bge_m3_indices")
    ap.add_argument("--v3-mode", action="store_true")
    ap.add_argument("--strict-sys-prompt", action="store_true")
    ap.add_argument("--schema-format", type=str, choices=["mschema", "ddl"], default="mschema")
    ap.add_argument("--pre-sql-dir", type=str, default="")
    ap.add_argument("--build-index-only", action="store_true")
    args = ap.parse_args()

    pdir = Path(args.data_dir) if args.data_dir else (ROOT_PROJECT / "data" / "processed")
    rdir = ROOT_PROJECT / "results" / args.out_tag
    rdir.mkdir(parents=True, exist_ok=True)

    tables_by_id = {x["db_id"]: x for x in json.load(open(pdir / "tables.json", encoding="utf-8"))}
    train_items = json.load(open(pdir / "train.json", encoding="utf-8"))

    print(f"=== Loading BAAI/bge-m3 on {args.embed_device} ===", flush=True)
    t0 = time.time()
    embedder = SentenceTransformer("BAAI/bge-m3", device=args.embed_device)
    print(f"=== Loaded BAAI/bge-m3 in {time.time() - t0:.1f}s ===", flush=True)

    preproc = MSchemaPreprocessor(
        processed_dir=pdir,
        tables_by_id=tables_by_id,
        train_items=train_items,
        embedder=embedder,
        col_prune_threshold=90,
        sem_val_threshold=0.48,
        skeleton_threshold=0.85,
        index_subdir=args.index_subdir,
        v3_mode=args.v3_mode,
    )

    if args.build_index_only:
        dev = json.load(open(pdir / "dev.json", encoding="utf-8"))
        for idx in [0, 120]:
            if idx < len(dev):
                print(f"\n================ SAMPLE PROMPT (dev[{idx}]) ================")
                print(preproc.build_prompt(dev[idx], mode="P2_mschema_dail_5shot", k_shot=3, pre_sql=dev[idx]["query"])[:1800])
        print("\n=== Offline BGE-M3 + BM25 + M-Schema index build & smoke check DONE! ===", flush=True)
        return

    evaluator = ViText2SQLEvaluator(processed_dir=pdir)
    cache = PersistentResponseCache(ROOT_PROJECT / "results" / "llm_cache.sqlite")
    sys_prompt = STRICT_VLLM_SYSTEM_PROMPT if args.strict_sys_prompt else None
    client = LocalVLLMClient(
        base_url=args.vllm_url,
        model_name=args.model,
        cache=cache,
        system_prompt=sys_prompt,
        api_key=args.api_key,
    )

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    master_file = rdir / "master_summary.json"
    all_summaries = json.load(open(master_file, encoding="utf-8")) if master_file.exists() else {}

    for sp in splits:
        items = json.load(open(pdir / f"{sp}.json", encoding="utf-8"))
        print(f"=== Pre-encoding {len(items)} {sp} questions & masked questions with BGE-M3 ===", flush=True)
        preproc.prewarm_queries([it["question"] for it in items])
        preproc.prewarm_queries([preproc._quick_mask_question(it["db_id"], it["question"]) for it in items])

        pre_sql_map = {}
        p1_dir = Path(args.pre_sql_dir) if args.pre_sql_dir else rdir
        p1_file = p1_dir / f"preds_{sp}_P1_mschema_0shot.sql"
        if p1_file.exists():
            lines = [l.rstrip("\n").split("\t")[0] for l in open(p1_file, encoding="utf-8")]
            if len(lines) >= len(items):
                pre_sql_map = {i: lines[i] for i in range(len(items))}
                print(f"=== Loaded {len(pre_sql_map)} Pre-SQLs from {p1_file} ===", flush=True)

        for mode in modes:
            print(f"\n=======================================================", flush=True)
            print(f"RUNNING: tag={args.out_tag} | split={sp} ({len(items)}) | mode={mode}", flush=True)
            print(f"=======================================================", flush=True)

            t_run = time.time()
            prompts = []
            for i, it in enumerate(items):
                p_sql = pre_sql_map.get(i) if mode == "P2_mschema_dail_5shot" else None
                prompts.append(
                    preproc.build_prompt(
                        it,
                        mode=mode,
                        k_shot=args.k_shot,
                        pre_sql=p_sql,
                        schema_format=args.schema_format,
                        strict_sys_prompt=args.strict_sys_prompt,
                    )
                )

            raw_resps = client.complete_batch(prompts, max_workers=args.workers, desc=f"{sp}:{mode}")
            pred_sqls = [
                normalize_sql_for_vitext2sql(raw, tables_by_id[it["db_id"]])
                for raw, it in zip(raw_resps, items)
            ]

            if mode == "P1_mschema_0shot":
                pre_sql_map = {i: pred_sqls[i] for i in range(len(pred_sqls))}

            with open(rdir / f"preds_{sp}_{mode}.sql", "w", encoding="utf-8") as f:
                for ps, it in zip(pred_sqls, items):
                    f.write(f"{ps}\t{it['db_id']}\n")

            eval_res = evaluator.evaluate_predictions(items, pred_sqls)
            elapsed = round(time.time() - t_run, 1)
            meta = {
                "out_tag": args.out_tag,
                "backend": "vllm",
                "model": args.model,
                "split": sp,
                "mode": mode,
                "k_shot": args.k_shot if mode in ("P2_mschema_dail_5shot", "P2_mschema_qmask_5shot") else 0,
                "num_items": len(items),
                "elapsed_sec": elapsed,
            }

            with open(rdir / f"summary_{sp}_{mode}.json", "w", encoding="utf-8") as f:
                json.dump({"meta": meta, "summary": eval_res["summary"]}, f, ensure_ascii=False, indent=2)
            with open(rdir / f"details_{sp}_{mode}.json", "w", encoding="utf-8") as f:
                json.dump(eval_res["details"], f, ensure_ascii=False, indent=2)

            s_all = eval_res["summary"]["all"]
            print(
                f"DONE [{sp} | {mode}] ({elapsed}s) -> "
                f"EM = {s_all['EM']:.2f}% ({s_all['em_count']}/{s_all['count']}) | "
                f"EX = {s_all['EX']:.2f}% ({s_all['ex_count']}/{s_all['count']}) | "
                f"ValidSQL = {s_all['ValidSQL']:.2f}%",
                flush=True,
            )
            for lv in ["easy", "medium", "hard", "extra"]:
                slv = eval_res["summary"][lv]
                print(f"   {lv:6s} (n={slv['count']:4d}): EM={slv['EM']:6.2f}% | EX={slv['EX']:6.2f}%", flush=True)

            all_summaries.setdefault(sp, {})[mode] = {"meta": meta, "summary": eval_res["summary"]}
            with open(master_file, "w", encoding="utf-8") as f:
                json.dump(all_summaries, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
