#!/usr/bin/env python3
"""
Phase 2.2 Self-Refine Ablation & Evaluation Runner (ViText2SQL DEV -> Auto-Pick Best -> TEST):
- Reuses V3.0 + Strict System Prompt greedy sql_0 (instant cache hit on DEV; generates & caches on TEST).
- Runs 4 controlled Self-Refine variants on DEV:
    A_hard_only          : HARD errors only (max 2 turns)
    B_hard_soft          : HARD (2t) + SOFT Gentle (1t, accept only if PASS)
    C_hard_soft_skel     : B + preserve SQL skeleton on SOFT
    D_hard_soft_skel_val : C + top-5 nearest DB values from Value Index on SOFT
- Logs Fixed / Broken / Net Gain split by HARD vs SOFT, picks best variant on DEV,
  then evaluates Baseline + Best Self-Refine on TEST (1,908).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

ROOT_PROJECT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
sys.path.insert(0, str(ROOT_PROJECT))

from sentence_transformers import SentenceTransformer

from src.evaluator import ViText2SQLEvaluator
from src.llm_clients import LocalVLLMClient, PersistentResponseCache, STRICT_VLLM_SYSTEM_PROMPT
from src.mschema_preproc import MSchemaPreprocessor
from src.postprocess import normalize_sql_for_vitext2sql
from src.self_refine import self_refine_one

VARIANTS = {
    "A_hard_only": dict(enable_soft=False, keep_skeleton_on_soft=False, use_where_samples=False),
    "B_hard_soft": dict(enable_soft=True, keep_skeleton_on_soft=False, use_where_samples=False),
    "C_hard_soft_skel": dict(enable_soft=True, keep_skeleton_on_soft=True, use_where_samples=False),
    "D_hard_soft_skel_val": dict(enable_soft=True, keep_skeleton_on_soft=True, use_where_samples=True),
}


def run_variant(
    variant_name: str,
    cfg: dict,
    items: List[dict],
    prompts: List[str],
    raw_resps_0: List[str],
    sqls_0: List[str],
    base_details: List[dict],
    pdir: Path,
    tables_by_id: dict,
    client: LocalVLLMClient,
    preproc: MSchemaPreprocessor,
    evaluator: ViText2SQLEvaluator,
    workers: int,
):
    t0 = time.time()
    n = len(items)
    refine_out = [None] * n

    def _work(i):
        it = items[i]
        db_id = it["db_id"]
        db_path = pdir / "database" / db_id / f"{db_id}.sqlite"
        return i, self_refine_one(
            sql_0=sqls_0[i],
            raw_resp_0=raw_resps_0[i],
            orig_prompt=prompts[i],
            db_id=db_id,
            db_path=db_path,
            canon_db=tables_by_id[db_id],
            client=client,
            preproc=preproc,
            **cfg,
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, i) for i in range(n)]
        for fut in as_completed(futs):
            idx, res = fut.result()
            refine_out[idx] = res

    final_sqls = [r["final_sql"] for r in refine_out]
    eval_res = evaluator.evaluate_predictions(items, final_sqls)
    elapsed = round(time.time() - t0, 1)

    # Compute Fixed / Broken / Net Gain split by HARD vs SOFT
    stats = {
        "HARD": {"triggered": 0, "changed": 0, "fixed": 0, "broken": 0},
        "SOFT": {"triggered": 0, "changed": 0, "fixed": 0, "broken": 0},
        "ALL": {"triggered": 0, "changed": 0, "fixed": 0, "broken": 0},
    }
    for bd, nd, ro in zip(base_details, eval_res["details"], refine_out):
        st = ro["trigger_status"]
        if ro["turns_used"] > 0 and st in ("HARD", "SOFT"):
            stats[st]["triggered"] += 1
            stats["ALL"]["triggered"] += 1
            if ro["changed"]:
                stats[st]["changed"] += 1
                stats["ALL"]["changed"] += 1
            b_ex, n_ex = bool(bd["ex"]), bool(nd["ex"])
            if (not b_ex) and n_ex:
                stats[st]["fixed"] += 1
                stats["ALL"]["fixed"] += 1
            elif b_ex and (not n_ex):
                stats[st]["broken"] += 1
                stats["ALL"]["broken"] += 1

    s_all = eval_res["summary"]["all"]
    print(
        f"[{variant_name:20s}] ({elapsed:5.1f}s) | EM={s_all['EM']:6.2f}% ({s_all['em_count']}/{n}) | "
        f"EX={s_all['EX']:6.2f}% ({s_all['ex_count']}/{n}) | Valid={s_all['ValidSQL']:6.2f}% | "
        f"Trig={stats['ALL']['triggered']} | Fixed=+{stats['ALL']['fixed']} Broken=-{stats['ALL']['broken']} "
        f"Net={stats['ALL']['fixed']-stats['ALL']['broken']:+d} "
        f"(HARD: +{stats['HARD']['fixed']}/-{stats['HARD']['broken']} | SOFT: +{stats['SOFT']['fixed']}/-{stats['SOFT']['broken']})",
        flush=True,
    )
    return {
        "variant": variant_name,
        "cfg": cfg,
        "elapsed_sec": elapsed,
        "avg_refine_sec": round(elapsed / max(1, n), 3),
        "stats": stats,
        "summary": eval_res["summary"],
        "details": eval_res["details"],
        "final_sqls": final_sqls,
        "refine_trace": refine_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-url", type=str, default="http://127.0.0.1:18009")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--model", type=str, default="qwen3.5-9b")
    ap.add_argument("--cache-model-name", type=str, default="qwen3.5-9b")
    ap.add_argument("--embed-device", type=str, default="cpu")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--k-shot", type=int, default=5)
    ap.add_argument("--base-tag", type=str, default="qwen3_5_9b_v3_sysprompt")
    ap.add_argument("--out-tag", type=str, default="qwen3_5_9b_v3_selfrefine")
    args = ap.parse_args()

    pdir = ROOT_PROJECT / "data" / "processed"
    base_dir = ROOT_PROJECT / "results" / args.base_tag
    out_dir = ROOT_PROJECT / "results" / args.out_tag
    base_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables_by_id = {x["db_id"]: x for x in json.load(open(pdir / "tables.json", encoding="utf-8"))}
    train_items = json.load(open(pdir / "train.json", encoding="utf-8"))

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
    evaluator = ViText2SQLEvaluator(processed_dir=pdir)
    cache = PersistentResponseCache(ROOT_PROJECT / "results" / "llm_cache.sqlite")
    client = LocalVLLMClient(
        base_url=args.vllm_url,
        model_name=args.model,
        cache=cache,
        system_prompt=STRICT_VLLM_SYSTEM_PROMPT,
        api_key=args.api_key,
        cache_model_name=args.cache_model_name,
    )

    def _get_baseline(split: str):
        items = json.load(open(pdir / f"{split}.json", encoding="utf-8"))
        print(f"\n=== Preparing {split.upper()} ({len(items)}) V3.0 + Strict SysPrompt Baseline ===", flush=True)
        preproc.prewarm_queries([it["question"] for it in items])
        preproc.prewarm_queries([preproc._quick_mask_question(it["db_id"], it["question"]) for it in items])
        prompts = [
            preproc.build_prompt(
                it,
                mode="P2_mschema_qmask_5shot",
                k_shot=args.k_shot,
                pre_sql=None,
                schema_format="mschema",
                strict_sys_prompt=True,
            )
            for it in items
        ]
        t_b = time.time()
        raw_resps = client.complete_batch(prompts, max_workers=args.workers, desc=f"{split}:baseline_sysp")
        pred_sqls = [
            normalize_sql_for_vitext2sql(raw, tables_by_id[it["db_id"]])
            for raw, it in zip(raw_resps, items)
        ]
        ev = evaluator.evaluate_predictions(items, pred_sqls)
        el = round(time.time() - t_b, 1)
        s = ev["summary"]["all"]
        print(
            f"[BASELINE {split:4s}     ] ({el:5.1f}s) | EM={s['EM']:6.2f}% ({s['em_count']}/{len(items)}) | "
            f"EX={s['EX']:6.2f}% ({s['ex_count']}/{len(items)}) | Valid={s['ValidSQL']:6.2f}%",
            flush=True,
        )
        # Save baseline to base_dir so TEST Strict SysPrompt is also recorded cleanly
        with open(base_dir / f"preds_{split}_P2_mschema_qmask_5shot.sql", "w", encoding="utf-8") as f:
            for ps, it in zip(pred_sqls, items):
                f.write(f"{ps}\t{it['db_id']}\n")
        meta = {
            "out_tag": args.base_tag,
            "backend": "vllm",
            "model": args.model,
            "split": split,
            "mode": "P2_mschema_qmask_5shot",
            "k_shot": args.k_shot,
            "num_items": len(items),
            "elapsed_sec": el,
        }
        with open(base_dir / f"summary_{split}_P2_mschema_qmask_5shot.json", "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "summary": ev["summary"]}, f, ensure_ascii=False, indent=2)
        with open(base_dir / f"details_{split}_P2_mschema_qmask_5shot.json", "w", encoding="utf-8") as f:
            json.dump(ev["details"], f, ensure_ascii=False, indent=2)
        mf = base_dir / "master_summary.json"
        ms = json.load(open(mf, encoding="utf-8")) if mf.exists() else {}
        ms.setdefault(split, {})["P2_mschema_qmask_5shot"] = {"meta": meta, "summary": ev["summary"]}
        json.dump(ms, open(mf, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return items, prompts, raw_resps, pred_sqls, ev

    # 1. DEV Ablation (A, B, C, D)
    dev_items, dev_prompts, dev_raws, dev_sqls, dev_base_ev = _get_baseline("dev")
    ablation_results = {}
    for vname, cfg in VARIANTS.items():
        ablation_results[vname] = run_variant(
            vname, cfg, dev_items, dev_prompts, dev_raws, dev_sqls, dev_base_ev["details"],
            pdir, tables_by_id, client, preproc, evaluator, args.workers,
        )

    # Save full DEV ablation report
    ablation_summary = {
        "baseline_dev": dev_base_ev["summary"],
        "variants": {
            k: {
                "cfg": v["cfg"],
                "elapsed_sec": v["elapsed_sec"],
                "avg_refine_sec": v["avg_refine_sec"],
                "stats": v["stats"],
                "summary": v["summary"],
            }
            for k, v in ablation_results.items()
        },
    }
    json.dump(ablation_summary, open(out_dir / "dev_ablation_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # Pick winning variant by highest DEV EX (tie-break: DEV EM; fallback to A_hard_only if SOFT net <= 0)
    best_name = max(
        ablation_results.keys(),
        key=lambda k: (
            ablation_results[k]["summary"]["all"]["EX"],
            ablation_results[k]["summary"]["all"]["EM"],
            -int(ablation_results[k]["cfg"]["enable_soft"]),
        ),
    )
    best_dev = ablation_results[best_name]
    print(f"\n=== SELECTED BEST VARIANT ON DEV: {best_name} (EX={best_dev['summary']['all']['EX']:.2f}%, EM={best_dev['summary']['all']['EM']:.2f}%) ===", flush=True)

    # 2. TEST Evaluation (Baseline Strict SysPrompt + Best Self-Refine)
    test_items, test_prompts, test_raws, test_sqls, test_base_ev = _get_baseline("test")
    best_test = run_variant(
        best_name, VARIANTS[best_name], test_items, test_prompts, test_raws, test_sqls, test_base_ev["details"],
        pdir, tables_by_id, client, preproc, evaluator, args.workers,
    )

    # Save standard benchmark files for best variant on DEV & TEST
    master = {}
    for sp, items_sp, res_sp in [("dev", dev_items, best_dev), ("test", test_items, best_test)]:
        mode_tag = "P2_mschema_qmask_5shot"
        with open(out_dir / f"preds_{sp}_{mode_tag}.sql", "w", encoding="utf-8") as f:
            for ps, it in zip(res_sp["final_sqls"], items_sp):
                f.write(f"{ps}\t{it['db_id']}\n")
        meta = {
            "out_tag": args.out_tag,
            "backend": "vllm",
            "model": args.model,
            "split": sp,
            "mode": mode_tag,
            "best_variant": best_name,
            "k_shot": args.k_shot,
            "num_items": len(items_sp),
            "elapsed_sec": res_sp["elapsed_sec"],
            "refine_stats": res_sp["stats"],
        }
        json.dump({"meta": meta, "summary": res_sp["summary"]}, open(out_dir / f"summary_{sp}_{mode_tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump(res_sp["details"], open(out_dir / f"details_{sp}_{mode_tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        master.setdefault(sp, {})[mode_tag] = {"meta": meta, "summary": res_sp["summary"]}

    json.dump(master, open(out_dir / "master_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n=== ALL SELF-REFINE ABLATION & TEST EVALUATION DONE! ===", flush=True)


if __name__ == "__main__":
    main()
