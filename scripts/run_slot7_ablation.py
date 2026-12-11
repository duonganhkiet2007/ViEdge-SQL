#!/usr/bin/env python3
"""
A/B Test for Slot 7 Alternatives on DEV (954) using `kaggle_chi`:
  - Option A: `pot_sample_2` (PoT Pandas -> SQL, T=0.6, enable_thinking=False, max_tokens=768)
  - Option B: `full_ddl_cia` (Full CREATE TABLE DDL + CIA, T=0.2, enable_thinking=False, max_tokens=768)
Runs both branches + Self-Refine D, saves to `outputs/slot7_ablation_dev.jsonl`,
and compares against `outputs/generator_v2_candidates.jsonl` (6 base slots + cte_prefix).
"""
import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT_PROJECT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
sys.path.insert(0, str(ROOT_PROJECT))

from sentence_transformers import SentenceTransformer

from src.evaluator import ViText2SQLEvaluator
from src.llm_clients import STRICT_VLLM_SYSTEM_PROMPT
from src.mschema_preproc import MSchemaPreprocessor
from src.multi_generator import (
    BRANCH_WEIGHTS_V2,
    CandidateResult,
    SUFFIX_POT,
    build_shared_prefix,
    extract_sql_safe,
    refine_candidate_pool,
    weighted_majority_vote_v2,
)
from src.multi_vllm_pool import MultiVLLMPoolClient

SUFFIX_CIA_V2 = (
    "### Strategy: Contextual Information Augmentation (CIA)\n"
    "Before writing SQL, list 3 concise lines:\n"
    "- Elements: exact tables and columns needed.\n"
    "- Conditions: WHERE/HAVING filters with exact values from [Value Grounding].\n"
    "- Keywords: required SQL clauses (DISTINCT, GROUP BY, HAVING, EXCEPT, ORDER BY, LIMIT).\n\n"
    "Then output the final SQLite query inside a single ```sql ... ``` block."
)


def build_full_ddl(preproc: MSchemaPreprocessor, db_id: str, col_values: dict) -> str:
    """Render full CREATE TABLE DDL (all tables, PKs, FKs, and sample values)."""
    meta = preproc.meta_by_db[db_id]
    db = preproc.tables_by_id[db_id]
    tabs_orig = db["table_names_original"]
    cols_orig = db["column_names_original"]

    fks_by_tab = defaultdict(list)
    for st, sc, tt, tc in meta["foreign_keys"]:
        fks_by_tab[st].append((cols_orig[sc][1], tabs_orig[tt], cols_orig[tc][1]))

    ddl_blocks = []
    for t in meta["tables"]:
        t_idx = t["table_idx"]
        pks = [c["name"] for c in t["columns"] if c["is_pk"]]
        body = []
        for c in t["columns"]:
            c_idx = c["col_idx"]
            col_def = f"    {c['name']} {c['type']}"
            if len(pks) == 1 and c["is_pk"]:
                col_def += " PRIMARY KEY"
            vals_to_show = col_values.get((t_idx, c_idx)) or c["samples"][:3]
            cmt = ""
            if vals_to_show:
                v_fmt = ", ".join(f'"{v}"' for v in vals_to_show[:3])
                cmt = f"Examples: [{v_fmt}]"
            body.append((col_def, cmt))
        if len(pks) > 1:
            body.append((f"    PRIMARY KEY ({', '.join(pks)})", ""))
        for sc_n, tt_n, tc_n in fks_by_tab.get(t_idx, []):
            body.append((f"    FOREIGN KEY ({sc_n}) REFERENCES {tt_n}({tc_n})", ""))
        r = [f"CREATE TABLE {t['name']} ("]
        for i, (lsql, cmt) in enumerate(body):
            comma = "," if i < len(body) - 1 else ""
            r.append(f"{lsql}{comma} -- {cmt}" if cmt else f"{lsql}{comma}")
        r.append(");")
        ddl_blocks.append("\n".join(r))
    return "\n\n".join(ddl_blocks)


def run_slot7_for_item(
    q_idx: int,
    item: dict,
    preproc: MSchemaPreprocessor,
    pool: MultiVLLMPoolClient,
    db_dir: Path,
    k_shot: int = 3,
) -> dict:
    db_id = item["db_id"]
    canon_db = preproc.tables_by_id[db_id]
    db_path = db_dir / db_id / f"{db_id}.sqlite"

    shared_prefix, col_values, _ = build_shared_prefix(preproc, item, k_shot=k_shot)
    full_ddl = build_full_ddl(preproc, db_id, col_values)
    ddl_prefix, _, _ = build_shared_prefix(
        preproc,
        item,
        k_shot=k_shot,
        schema_override=full_ddl,
        schema_header="/* Dưới đây là toàn bộ cấu trúc CSDL SQLite ở định dạng CREATE TABLE DDL (sử dụng chính xác tên bảng và tên cột đã khai báo): */\n",
    )

    specs = [
        ("pot_sample_2", shared_prefix + "\n\n" + SUFFIX_POT, 0.6, 768),
        ("full_ddl_cia", ddl_prefix + "\n\n" + SUFFIX_CIA_V2, 0.2, 768),
    ]

    def _run_one_branch(bid: str, utxt: str, temp: float, max_tok: int) -> CandidateResult:
        t0 = time.time()
        msgs = [
            {"role": "system", "content": STRICT_VLLM_SYSTEM_PROMPT},
            {"role": "user", "content": utxt},
        ]
        raw_txt, pt, ct = pool.chat_complete(
            msgs, affinity_key=q_idx, temperature=temp, max_tokens=max_tok, n=1, enable_thinking=False
        )[0]
        lat = round(time.time() - t0, 2)
        ext_sql = extract_sql_safe(raw_txt, canon_db)
        ref_sql, was_ref, st, eh, ms, ex_p, ex_c = refine_candidate_pool(
            sql_0=ext_sql,
            raw_resp_0=raw_txt,
            user_prompt=utxt,
            db_id=db_id,
            db_path=db_path,
            canon_db=canon_db,
            pool=pool,
            preproc=preproc,
            affinity_key=q_idx,
            timeout=10.0,
        )
        return CandidateResult(
            branch_id=bid,
            raw_response=raw_txt,
            extracted_sql=ext_sql,
            refined_sql=ref_sql,
            was_refined=was_ref,
            exec_status=st,
            exec_result_hash=eh,
            exec_time_ms=ms,
            prompt_tokens=pt + ex_p,
            completion_tokens=ct + ex_c,
            gen_latency_s=lat,
        )

    with ThreadPoolExecutor(max_workers=2) as ex:
        res_list = list(ex.map(lambda sp: _run_one_branch(*sp), specs))

    return {
        "question_id": q_idx,
        "db_id": db_id,
        "candidates": [asdict(c) for c in res_list],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", type=str, default=str(ROOT_PROJECT / "kaggle_run" / "endpoints.json"))
    ap.add_argument("--exclude", type=str, default="kaggle_1,kaggle_2,kaggle_3,kaggle_phong")
    ap.add_argument("--data-dir", type=str, default=str(ROOT_PROJECT / "data" / "processed"))
    ap.add_argument("--v2-jsonl", type=str, default=str(ROOT_PROJECT / "outputs" / "generator_v2_candidates.jsonl"))
    ap.add_argument("--out-jsonl", type=str, default=str(ROOT_PROJECT / "outputs" / "slot7_ablation_dev.jsonl"))
    ap.add_argument("--out-tag", type=str, default="qwen3_5_9b_slot7_ablation")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--embed-device", type=str, default="cpu")
    args = ap.parse_args()

    pdir = Path(args.data_dir)
    out_dir = ROOT_PROJECT / "results" / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)

    exclude = [x.strip() for x in args.exclude.split(",") if x.strip()]
    pool = MultiVLLMPoolClient(Path(args.endpoints), exclude_names=exclude)
    print(f"=== Active Kaggle Pool: {[e['name'] for e in pool.get_alive()]} ===", flush=True)

    tables_by_id = {x["db_id"]: x for x in json.load(open(pdir / "tables.json", encoding="utf-8"))}
    train_items = json.load(open(pdir / "train.json", encoding="utf-8"))
    items = json.load(open(pdir / "dev.json", encoding="utf-8"))

    embedder = SentenceTransformer("BAAI/bge-m3", device=args.embed_device)
    preproc = MSchemaPreprocessor(
        processed_dir=pdir,
        tables_by_id=tables_by_id,
        train_items=train_items,
        embedder=embedder,
        index_subdir="bge_m3_indices_v3",
        v3_mode=True,
    )
    preproc.prewarm_queries([it["question"] for it in items])
    preproc.prewarm_queries([preproc._quick_mask_question(it["db_id"], it["question"]) for it in items])

    done = {}
    if out_jsonl.exists():
        for line in open(out_jsonl, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done[int(r["question_id"])] = r
            except Exception:
                pass
        print(f"=== Resuming slot7 ablation: {len(done)}/{len(items)} ===", flush=True)

    todo = [i for i in range(len(items)) if i not in done]
    lock = threading.Lock()
    t0 = time.time()
    cnt = 0
    if todo:
        with open(out_jsonl, "a", encoding="utf-8") as jf:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(run_slot7_for_item, qi, items[qi], preproc, pool, pdir / "database", 3): qi for qi in todo}
                for fut in as_completed(futs):
                    qi = futs[fut]
                    rec = fut.result()
                    with lock:
                        done[qi] = rec
                        jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        jf.flush()
                        cnt += 1
                        if cnt % 25 == 0 or cnt == len(todo):
                            el = time.time() - t0
                            print(f"[slot7_ablation] {len(done)}/{len(items)} (+{cnt} in {el:.1f}s, {cnt/max(0.1,el):.2f} q/s)", flush=True)

    # Evaluate individual Option A & B + compare against v2 base 6 slots
    ev = ViText2SQLEvaluator(processed_dir=pdir)
    slot7_recs = [done[i] for i in range(len(items))]
    v2_recs = sorted([json.loads(l) for l in open(args.v2_jsonl, encoding="utf-8") if l.strip()], key=lambda r: r["question_id"])

    summary = {}
    for bid in ("pot_sample_2", "full_ddl_cia"):
        pb = [next(c["extracted_sql"] for c in r["candidates"] if c["branch_id"] == bid) for r in slot7_recs]
        pa = [next(c["refined_sql"] for c in r["candidates"] if c["branch_id"] == bid) for r in slot7_recs]
        eb = ev.evaluate_predictions(items, pb)["summary"]["all"]
        ea = ev.evaluate_predictions(items, pa)["summary"]["all"]
        summary[bid] = {"before": eb, "after": ea}
        print(f"Branch {bid:14s} | EX(pre)={eb['EX']:.2f}% | EX(post)={ea['EX']:.2f}% | EM={ea['EM']:.2f}% | Valid={ea['ValidSQL']:.2f}%", flush=True)

    # Compare 7-slot ensembles: Base6 + cte_prefix vs Base6 + pot_sample_2 vs Base6 + full_ddl_cia
    base6 = ("dc_greedy", "dc_sample_1", "dc_sample_2", "qp_greedy", "qp_sample_1", "pot_sample")
    BRANCH_WEIGHTS_V2["pot_sample_2"] = 0.5
    BRANCH_WEIGHTS_V2["full_ddl_cia"] = 0.5

    for label, slot7_name, src_recs in (
        ("v2 (Base6 + cte_prefix)", "cte_prefix", v2_recs),
        ("OptA (Base6 + pot_sample_2)", "pot_sample_2", slot7_recs),
        ("OptB (Base6 + full_ddl_cia)", "full_ddl_cia", slot7_recs),
    ):
        maj_preds = []
        all_branches_preds = defaultdict(list)
        for r_v2, r_s7 in zip(v2_recs, slot7_recs):
            cands = [CandidateResult(**c) for c in r_v2["candidates"] if c["branch_id"] in base6]
            s7_c = next(c for c in (r_v2 if slot7_name == "cte_prefix" else r_s7)["candidates"] if c["branch_id"] == slot7_name)
            cands.append(CandidateResult(**s7_c))
            maj_preds.append(weighted_majority_vote_v2(cands))
            for c in cands:
                all_branches_preds[c.branch_id].append(c.refined_sql)
        emaj = ev.evaluate_predictions(items, maj_preds)["summary"]["all"]
        b_ex = {b: [d["ex"] for d in ev.evaluate_predictions(items, ps)["details"]] for b, ps in all_branches_preds.items()}
        oracle = sum(1 for i in range(len(items)) if any(b_ex[b][i] for b in all_branches_preds))
        summary[label] = {"maj_ex": emaj["EX"], "maj_em": emaj["EM"], "oracle_ex": round(oracle / len(items) * 100, 2), "oracle_count": oracle}
        print(f"{label:30s} | Weighted Maj@7 EX={emaj['EX']:.2f}% | EM={emaj['EM']:.2f}% | Oracle Pass@7={oracle/len(items)*100:.2f}% ({oracle}/954)", flush=True)

    json.dump(summary, open(out_dir / "summary_dev_slot7_ablation.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
