"""
Phase 2.3: 7-Candidate Multi-Generator (Wave 1 + 0-LLM Simplified Schema + Wave 2)
+ Execution-Guided Self-Refine D + Execution Clustering (Maj@7).
"""
import hashlib
import json
import re
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.dail_pipeline import sql2skeleton
from src.llm_clients import STRICT_VLLM_SYSTEM_PROMPT
from src.mschema_preproc import MSchemaPreprocessor, extract_regex_hints
from src.multi_vllm_pool import MultiVLLMPoolClient
from src.postprocess import normalize_sql_for_vitext2sql
from src.schema_linking import fk_steiner_closure
from src.self_refine import (
    _build_followup_feedback,
    _build_turn1_feedback,
    execute_sqlite,
    get_nearest_where_samples,
)

try:
    import sqlglot
    from sqlglot import exp as sg_exp
    HAS_SQLGLOT = True
except Exception:
    HAS_SQLGLOT = False

USE_CTE_FALLBACK = False

# Per-candidate SQLite execution timeout (seconds). ViText2SQL default 10s; the BIRD runner sets 30s
# (the official BIRD evaluation also uses 30s) because large BIRD databases can be slow on correct SQL.
EXEC_TIMEOUT_S = 10.0

SUFFIX_QP = (
    "### Strategy: Query Execution Plan\n"
    "Before writing the SQL, briefly outline a 3-step execution plan like a SQLite engine:\n"
    "1. Tables & Joins: Identify the exact tables to scan and the foreign-key JOIN paths.\n"
    "2. Filtering & Aggregation: Specify WHERE conditions (using exact values from [Value Grounding]), GROUP BY, HAVING, and calculations.\n"
    "3. Output: Confirm the exact SELECT columns (no extra columns, exact order) and ORDER BY / LIMIT.\n\n"
    "Then output the final SQLite query inside a single ```sql ... ``` block."
)

SUFFIX_DC = (
    "### Strategy: Divide and Conquer\n"
    "Decompose the question into smaller independent sub-questions:\n"
    "1. Solve each sub-question as a modular step (using CTEs `WITH ... AS` or subqueries if needed).\n"
    "2. Combine the partial logic and simplify/optimize into a clean, executable SQLite query.\n\n"
    "Output the final SQLite query inside a single ```sql ... ``` block."
)

SUFFIX_POT = (
    "### Strategy: Program of Thoughts (Pandas -> SQL)\n"
    "Assume each table is stored as a pandas DataFrame in `db[table_name]`.\n"
    "1. First, write 3-6 concise lines of Python/pandas code to compute the exact answer.\n"
    "2. Then, translate that exact pandas logic into a single executable SQLite query "
    "(handle NULLs explicitly and follow SQLite dialect).\n\n"
    "Output the final SQLite query inside a single ```sql ... ``` block."
)

SUFFIX_CTE = (
    "### Strategy: CTE-First SQL Generation\n"
    "Solve the question by structuring the SQLite query with Common Table Expressions (`WITH ... AS`) "
    "to separate filtering, joining, and aggregation cleanly before the final SELECT.\n\n"
    "Output the final SQLite query inside a single ```sql ... ``` block."
)

SUFFIX_CTE_PREFIX = (
    "### Strategy: CTE-First SQL Generation\n"
    "Solve the question using Common Table Expressions (`WITH ... AS`) to separate filtering, "
    "joining, and aggregation cleanly before the final SELECT. "
    "Output only the SQLite query inside a ```sql ... ``` block."
)

CTE_PREFILL = "```sql\nWITH "

SUFFIX_CIA = (
    "### Strategy: Focused Schema & Component Alignment\n"
    "Using ONLY the simplified schema above, briefly list:\n"
    "- Elements: exact tables and columns needed.\n"
    "- Conditions: exact WHERE/HAVING filters and value formats.\n"
    "- Keywords: key SQL clauses needed (e.g., DISTINCT, GROUP BY, ORDER BY, LIMIT, EXCEPT/INTERSECT).\n\n"
    "Then write the final executable SQLite query inside a single ```sql ... ``` block."
)

BRANCH_ORDER = [
    "qp_greedy",
    "qp_sample_1",
    "qp_sample_2",
    "dc_sample",
    "pot_sample",
    "dv_mschema",
    "dv_ddl",
]

BRANCH_ORDER_V2 = [
    "dc_greedy",
    "dc_sample_1",
    "dc_sample_2",
    "qp_greedy",
    "qp_sample_1",
    "pot_sample",
    "pot_sample_2",
]

BRANCH_WEIGHTS_V2 = {
    "dc_greedy": 1.0,
    "dc_sample_1": 1.0,
    "dc_sample_2": 1.0,
    "qp_greedy": 1.0,
    "qp_sample_1": 1.0,
    "pot_sample": 0.5,
    "pot_sample_2": 0.5,
}


@dataclass
class CandidateResult:
    branch_id: str
    raw_response: str
    extracted_sql: str
    refined_sql: str
    was_refined: bool
    exec_status: str          # "OK" | "SOFT_EMPTY" | "HARD_ERROR" | "TIMEOUT"
    exec_result_hash: str
    exec_time_ms: float
    prompt_tokens: int
    completion_tokens: int
    gen_latency_s: float = 0.0


def extract_sql_safe(text: str, canon_db: dict) -> str:
    """
    Safe SQL extraction for multi-block responses (PoT with ```python + ```sql, or <think> blocks):
    1. Strip <think>...</think> (and unclosed <think> tail if truncated).
    2. Find ALL ```sql ... ``` blocks and pick the LAST one (avoids picking ```python block!).
    3. Normalize via normalize_sql_for_vitext2sql.
    """
    if not text:
        return "SELECT 1"
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1].strip()
    sql_blocks = re.findall(r"```(?:sql|sqlite)\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if sql_blocks:
        return normalize_sql_for_vitext2sql(sql_blocks[-1].strip(), canon_db)
    # Fallback: last generic fenced block that contains SELECT/WITH (skip python blocks)
    all_blocks = re.findall(r"```([a-zA-Z]*)\s*(.*?)```", cleaned, flags=re.DOTALL)
    for lang, blk in reversed(all_blocks):
        if lang.lower() in ("python", "py"):
            continue
        if re.search(r"\b(select|with)\b", blk, flags=re.IGNORECASE):
            return normalize_sql_for_vitext2sql(blk.strip(), canon_db)
    return normalize_sql_for_vitext2sql(cleaned, canon_db)


def execute_and_hash(sql: str, db_path: Path, timeout: float = 10.0) -> Tuple[str, str, str, float]:
    """
    Execute SQLite query, return (exec_status, feedback, exec_result_hash, exec_time_ms).
    exec_status in {"OK", "SOFT_EMPTY", "HARD_ERROR", "TIMEOUT"}.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    t0 = time.time()
    conn.set_progress_handler(lambda: 1 if (time.time() - t0) > timeout else 0, 10000)
    try:
        rows = conn.cursor().execute(sql).fetchmany(1000)
        elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    except Exception as e:
        elapsed_ms = round((time.time() - t0) * 1000.0, 2)
        msg = str(e)
        if "interrupted" in msg.lower():
            return "TIMEOUT", f"Execution timeout (> {timeout:.1f}s)", "ERR:TIMEOUT", elapsed_ms
        return "HARD_ERROR", msg, "ERR:HARD", elapsed_ms
    finally:
        conn.close()

    if not rows:
        return "SOFT_EMPTY", "Query returned 0 rows ([]).", "EMPTY:0", elapsed_ms
    if all(all(v is None for v in r) for r in rows):
        return "SOFT_EMPTY", f"Query returned only NULL/None values: {rows[:3]}.", "EMPTY:NULL", elapsed_ms

    # Normalize result for clustering: round floats to 4 decimals; sort rows if no ORDER BY
    norm_rows = []
    for r in rows:
        nr = []
        for v in r:
            if isinstance(v, float):
                nr.append(round(v, 4))
            elif v is None:
                nr.append("__NULL__")
            else:
                nr.append(str(v).strip())
        norm_rows.append(tuple(nr))
    has_order_by = bool(re.search(r"\border\s+by\b", sql, flags=re.IGNORECASE))
    if not has_order_by:
        norm_rows.sort(key=lambda t: json.dumps(t, ensure_ascii=False))
    h = hashlib.sha256(json.dumps(norm_rows, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return "OK", f"Returned {len(rows)} rows.", h, elapsed_ms


def build_shared_prefix(
    preproc: MSchemaPreprocessor,
    item: dict,
    k_shot: int = 3,
    schema_override: Optional[str] = None,
    schema_header: Optional[str] = None,
) -> Tuple[str, Dict[Tuple[int, int], List[str]], Set[Tuple[int, int]]]:
    """
    Build byte-identical Shared Prefix for Wave 1 (Full Soft M-Schema + 3-shot + Value Grounding + Hint + Question),
    or Wave 2 when `schema_override` (Simplified M-Schema / Simplified DDL) is supplied.
    """
    db_id = item["db_id"]
    question = item["question"].strip()
    meta = preproc.meta_by_db[db_id]
    db = preproc.tables_by_id[db_id]

    hints = extract_regex_hints(question)
    col_values, _ = preproc.ground_values(db_id, question)
    top_k = 28 if meta["num_cols"] >= preproc.col_prune_threshold else 15
    s_ret = preproc.retrieve_columns(db_id, question, set(col_values.keys()), top_k=top_k)

    if schema_override is not None:
        schema_str = schema_override
        hdr = schema_header or "/* Dưới đây là cấu trúc CSDL SQLite rút gọn (sử dụng chính xác tên bảng và tên cột đã khai báo): */\n"
    else:
        schema_str = preproc.format_adaptive_mschema(db_id, s_ret, col_values)
        hdr = "/* Dưới đây là cấu trúc CSDL SQLite ở định dạng M-Schema (sử dụng chính xác tên bảng và tên cột đã khai báo): */\n"

    # 3-shot Skeleton Examples (No-PreSQL, BGE-M3 Masked Question)
    exs = preproc.select_dail_examples_bge(db_id, question, k=k_shot, pre_sql=None)
    ex_lines = [
        "/* Một số ví dụ câu hỏi và câu lệnh SQLite SQL tương tự "
        "(chỉ tham khảo cấu trúc logic SQL, tuyệt đối không copy tên bảng/cột từ ví dụ): */"
    ]
    for ex in exs:
        ex_lines.append(f"/* Câu hỏi: {ex['question']} */\n{ex['query']}")

    blocks = [hdr + schema_str, "\n\n".join(ex_lines)]

    if col_values:
        val_lines = []
        tabs_orig = db["table_names_original"]
        cols_orig = db["column_names_original"]
        for (ti, ci), vals in list(col_values.items())[:8]:
            v_fmt = ", ".join(f"'{v}'" for v in vals[:3])
            val_lines.append(f"  {preproc.qident(tabs_orig[ti])}.{preproc.qident(cols_orig[ci][1])} = [{v_fmt}]")
        blocks.append("[Value Grounding]\n" + "\n".join(val_lines))

    if hints:
        blocks.append("[Hint]\n" + "\n".join(f"- {h}" for h in hints))

    # BIRD: external knowledge shipped with every question (formulas, value mappings, column meanings).
    evidence = (item.get("evidence") or "").strip()
    if evidence:
        blocks.append(
            "[Evidence]\n"
            "/* External knowledge for this question: follow these definitions, formulas and value mappings exactly. */\n"
            f"{evidence}"
        )

    blocks.append(f"### Question\n{question}")
    return "\n\n".join(blocks), col_values, s_ret


def build_simplified_schemas(
    preproc: MSchemaPreprocessor,
    db_id: str,
    anchor_sql: Optional[str],
    col_values: Dict[Tuple[int, int], List[str]],
    s_ret: Set[Tuple[int, int]],
) -> Tuple[str, str]:
    """
    0-LLM Simplified Schema Builder:
    Extract tables from anchor_sql (sqlglot + regex fallback) U Value Grounding tables + FK bridge tables,
    then render Simplified M-Schema and Simplified DDL.
    """
    meta = preproc.meta_by_db[db_id]
    db = preproc.tables_by_id[db_id]
    tabs_orig = db["table_names_original"]
    tab_low_to_idx = {t.lower(): i for i, t in enumerate(tabs_orig)}

    seed_tables: Set[int] = {ti for ti, _ in col_values.keys()}

    if anchor_sql:
        parsed_tabs = set()
        if HAS_SQLGLOT:
            try:
                tree = sqlglot.parse_one(anchor_sql, read="sqlite")
                for tbl in tree.find_all(sg_exp.Table):
                    tn = (tbl.name or "").strip().lower()
                    if tn in tab_low_to_idx:
                        parsed_tabs.add(tab_low_to_idx[tn])
            except Exception:
                pass
        if not parsed_tabs:
            sql_low = anchor_sql.lower()
            for t_low, ti in tab_low_to_idx.items():
                if re.search(r"(?<![a-z0-9_à-ỹ])" + re.escape(t_low) + r"(?![a-z0-9_à-ỹ])", sql_low):
                    parsed_tabs.add(ti)
        seed_tables |= parsed_tabs

    if not seed_tables:
        keep_tables = set(range(meta["num_tables"]))
    else:
        keep_tables = fk_steiner_closure(seed_tables, db)

    # Render Simplified M-Schema (all cols + PK/FK + samples for kept tables)
    m_lines = [f"【DB_ID】 {db_id}", "【Schema】"]
    for t in meta["tables"]:
        t_idx = t["table_idx"]
        if t_idx not in keep_tables:
            continue
        m_lines.append(f"# Table: {t['name']}")
        c_strs = []
        for c in t["columns"]:
            c_idx = c["col_idx"]
            parts = [f"{c['name']}:{c['type']}"]
            if c["is_pk"]:
                parts.append("Primary Key")
            if c["desc"] and c["desc"] != c["name"]:
                parts.append(c["desc"])
            vals_to_show = col_values.get((t_idx, c_idx)) or c["samples"][:3]
            if vals_to_show:
                v_fmt = ", ".join(f'"{v}"' for v in vals_to_show[:3])
                parts.append(f"Examples: [{v_fmt}]")
            c_strs.append("  (" + ", ".join(parts) + ")")
        m_lines.append("[\n" + ",\n".join(c_strs) + "\n]")

    cols_orig = db["column_names_original"]
    fk_lines = []
    fks_by_tab = defaultdict(list)
    for st, sc, tt, tc in meta["foreign_keys"]:
        if st in keep_tables and tt in keep_tables:
            fk_lines.append(f"{tabs_orig[st]}.{cols_orig[sc][1]} = {tabs_orig[tt]}.{cols_orig[tc][1]}")
            fks_by_tab[st].append((cols_orig[sc][1], tabs_orig[tt], cols_orig[tc][1]))
    if fk_lines:
        m_lines.append("【Foreign keys】")
        m_lines.extend(fk_lines)
    simp_mschema = "\n".join(m_lines)

    # Render Simplified CREATE TABLE DDL
    ddl_blocks = []
    for t in meta["tables"]:
        t_idx = t["table_idx"]
        if t_idx not in keep_tables:
            continue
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
    simp_ddl = "\n\n".join(ddl_blocks)
    return simp_mschema, simp_ddl


def refine_candidate_pool(
    sql_0: str,
    raw_resp_0: str,
    user_prompt: str,
    db_id: str,
    db_path: Path,
    canon_db: dict,
    pool: MultiVLLMPoolClient,
    preproc: MSchemaPreprocessor,
    affinity_key: int,
    timeout: float = 10.0,
) -> Tuple[str, bool, str, str, float, int, int]:
    """
    Run Self-Refine D (D_hard_soft_skel_val: HARD 2 turns, SOFT Gentle 1 turn + skeleton guard + top-5 nearest DB values)
    via MultiVLLMPoolClient using the same endpoint affinity.
    Returns (final_sql, was_refined, exec_status, exec_hash, exec_ms, extra_ptok, extra_ctok).
    """
    st0, fb0, h0, ms0 = execute_and_hash(sql_0, db_path, timeout=timeout)
    if st0 == "OK":
        return sql_0, False, st0, h0, ms0, 0, 0

    is_hard = st0 in ("HARD_ERROR", "TIMEOUT")
    max_turns = 2 if is_hard else 1
    where_samples = get_nearest_where_samples(sql_0, db_id, preproc, top_k=5) if (st0 == "SOFT_EMPTY") else ""

    messages = [
        {"role": "system", "content": STRICT_VLLM_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": f"```sql\n{sql_0}\n```"},
        {"role": "user", "content": _build_turn1_feedback("HARD" if is_hard else "SOFT", fb0, where_samples)},
    ]

    best_sql, best_st, best_h, best_ms = sql_0, st0, h0, ms0
    curr_sql = sql_0
    skel_0 = sql2skeleton(sql_0, canon_db) if not is_hard else None
    ex_p, ex_c = 0, 0

    for turn in range(max_turns):
        resp, pt, ct = pool.chat_complete(
            messages, affinity_key=affinity_key, temperature=0.0, max_tokens=512, n=1, enable_thinking=False
        )[0]
        ex_p += pt
        ex_c += ct
        new_sql = extract_sql_safe(resp, canon_db)
        messages.append({"role": "assistant", "content": resp})

        if new_sql.strip().lower() == curr_sql.strip().lower():
            break

        nst, nfb, nh, nms = execute_and_hash(new_sql, db_path, timeout=timeout)
        curr_sql = new_sql

        if is_hard:
            if nst not in ("HARD_ERROR", "TIMEOUT"):
                best_sql, best_st, best_h, best_ms = new_sql, nst, nh, nms
                if nst == "OK":
                    break
        else:
            if nst == "OK":
                if skel_0 is None or sql2skeleton(new_sql, canon_db) == skel_0:
                    best_sql, best_st, best_h, best_ms = new_sql, nst, nh, nms
                break

        if turn < max_turns - 1:
            messages.append({"role": "user", "content": _build_followup_feedback(nst, nfb)})

    changed = best_sql.strip().lower() != sql_0.strip().lower()
    return best_sql, changed, best_st, best_h, best_ms, ex_p, ex_c


def majority_vote_7(candidates: List[CandidateResult]) -> str:
    """
    Execution-based Majority Voting (Maj@7) with exact 4 tie-breaking rules:
    1. Highest cluster vote count (excluding HARD_ERROR / TIMEOUT).
    2. Non-empty OK > SOFT_EMPTY.
    3. Cluster containing `qp_greedy`.
    4. Fastest average exec_time_ms (or shortest SQL).
    Representative in winning cluster: fastest exec_time_ms (tie-break shortest SQL).
    """
    valid = [c for c in candidates if c.exec_status in ("OK", "SOFT_EMPTY")]
    if not valid:
        for c in candidates:
            if c.branch_id == "qp_greedy":
                return c.refined_sql
        return candidates[0].refined_sql

    clusters: Dict[str, List[CandidateResult]] = defaultdict(list)
    for c in valid:
        clusters[c.exec_result_hash].append(c)

    def _cluster_key(items: List[CandidateResult]):
        cnt = len(items)
        is_ok = 1 if any(x.exec_status == "OK" for x in items) else 0
        has_qp = 1 if any(x.branch_id == "qp_greedy" for x in items) else 0
        avg_ms = sum(x.exec_time_ms for x in items) / len(items)
        min_len = min(len(x.refined_sql) for x in items)
        return (cnt, is_ok, has_qp, -avg_ms, -min_len)

    best_cluster = max(clusters.values(), key=_cluster_key)
    rep = min(best_cluster, key=lambda x: (x.exec_time_ms, len(x.refined_sql)))
    return rep.refined_sql


def generate_7_candidates_for_item(
    q_idx: int,
    item: dict,
    preproc: MSchemaPreprocessor,
    pool: MultiVLLMPoolClient,
    db_dir: Path,
    k_shot: int = 3,
    use_cte_fallback: bool = USE_CTE_FALLBACK,
) -> dict:
    """Run Wave 1 (5 candidates) -> Simplified Schema -> Wave 2 (2 candidates) -> Self-Refine D -> Maj@7."""
    db_id = item["db_id"]
    canon_db = preproc.tables_by_id[db_id]
    db_path = db_dir / db_id / f"{db_id}.sqlite"

    shared_prefix, col_values, s_ret = build_shared_prefix(preproc, item, k_shot=k_shot)

    def _call_branch(branch_id: str, user_text: str, temp: float, max_tok: int, n: int, thinking: bool):
        t0 = time.time()
        msgs = [
            {"role": "system", "content": STRICT_VLLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        outs = pool.chat_complete(
            msgs, affinity_key=q_idx, temperature=temp, max_tokens=max_tok, n=n, enable_thinking=thinking
        )
        lat = round(time.time() - t0, 2)
        return branch_id, user_text, outs, lat

    pot_suffix = SUFFIX_CTE if use_cte_fallback else SUFFIX_POT

    # --- WAVE 1: 4 concurrent API calls (producing 5 candidates) sharing 100% prefix ---
    w1_specs = [
        ("qp_greedy", shared_prefix + "\n\n" + SUFFIX_QP, 0.0, 1536, 1, True),
        ("qp_sample", shared_prefix + "\n\n" + SUFFIX_QP, 0.6, 1536, 2, True),
        ("dc_sample", shared_prefix + "\n\n" + SUFFIX_DC, 0.6, 1536, 1, True),
        ("pot_sample", shared_prefix + "\n\n" + pot_suffix, 0.2, 768, 1, False),
    ]
    w1_raw = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_call_branch, *sp) for sp in w1_specs]
        for fut in futs:
            bid, utxt, outs, lat = fut.result()
            if bid == "qp_sample":
                w1_raw["qp_sample_1"] = (utxt, outs[0], lat)
                w1_raw["qp_sample_2"] = (utxt, outs[1], lat)
            else:
                w1_raw[bid] = (utxt, outs[0], lat)

    # Extract Wave 1 SQLs & pick anchor_sql for 0-LLM Simplified Schema Builder
    w1_extracted = {}
    for bid in ["qp_greedy", "qp_sample_1", "qp_sample_2", "dc_sample", "pot_sample"]:
        _, (raw_txt, _, _), _ = w1_raw[bid]
        w1_extracted[bid] = extract_sql_safe(raw_txt, canon_db)

    anchor_sql = None
    for cand_bid in ["qp_greedy", "qp_sample_1", "qp_sample_2", "dc_sample"]:
        st_a, _, _, _ = execute_and_hash(w1_extracted[cand_bid], db_path, timeout=5.0)
        if st_a not in ("HARD_ERROR", "TIMEOUT"):
            anchor_sql = w1_extracted[cand_bid]
            break

    simp_mschema, simp_ddl = build_simplified_schemas(preproc, db_id, anchor_sql, col_values, s_ret)
    p_mschema, _, _ = build_shared_prefix(
        preproc, item, k_shot=k_shot, schema_override=simp_mschema,
        schema_header="/* Dưới đây là cấu trúc CSDL SQLite rút gọn ở định dạng M-Schema (chỉ gồm các bảng liên quan): */\n",
    )
    p_ddl, _, _ = build_shared_prefix(
        preproc, item, k_shot=k_shot, schema_override=simp_ddl,
        schema_header="/* Dưới đây là cấu trúc CSDL SQLite rút gọn ở định dạng CREATE TABLE DDL (chỉ gồm các bảng liên quan): */\n",
    )

    # --- WAVE 2: 2 concurrent Dual-View CIA candidates ---
    w2_specs = [
        ("dv_mschema", p_mschema + "\n\n" + SUFFIX_CIA, 0.2, 768, 1, False),
        ("dv_ddl", p_ddl + "\n\n" + SUFFIX_CIA, 0.2, 768, 1, False),
    ]
    w2_raw = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_call_branch, *sp) for sp in w2_specs]
        for fut in futs:
            bid, utxt, outs, lat = fut.result()
            w2_raw[bid] = (utxt, outs[0], lat)

    all_raw = {**w1_raw, **w2_raw}

    # --- Self-Refine D & Final Execution across all 7 candidates ---
    def _finalize(bid: str) -> CandidateResult:
        utxt, (raw_txt, pt, ct), lat = all_raw[bid]
        ext_sql = w1_extracted[bid] if bid in w1_extracted else extract_sql_safe(raw_txt, canon_db)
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
            timeout=EXEC_TIMEOUT_S,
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

    cands_map = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_finalize, bid): bid for bid in BRANCH_ORDER}
        for fut in futs:
            c = fut.result()
            cands_map[c.branch_id] = c

    candidates = [cands_map[bid] for bid in BRANCH_ORDER]
    maj_sql = majority_vote_7(candidates)
    return {
        "question_id": q_idx,
        "db_id": db_id,
        "question": item["question"],
        "gold_sql": item["query"],
        "candidates": [asdict(c) for c in candidates],
        "maj_selected_sql": maj_sql,
    }


def weighted_majority_vote_v2(candidates: List[CandidateResult]) -> str:
    """
    Final Locked 0-LLM Weighted Execution-based Majority Voting (Stage-1 Best: 85.85% DEV EX):
    - Weights: 1.0 for thinking branches (dc_*, qp_*); 0.5 for non-thinking (pot_sample, pot_sample_2).
    - Excludes HARD_ERROR / TIMEOUT.
    - Cluster ranking: (is_ok, adj_score = w_sum - 0.25 if all(was_refined), w_sum, has_dc_greedy, has_qp_greedy, -avg_ms, -min_len).
    - Cleanest representative: (was_refined=False, thinking, shortest SQL, fastest exec_time_ms).
    """
    valid = [c for c in candidates if c.exec_status in ("OK", "SOFT_EMPTY")]
    if not valid:
        for anchor in ("dc_greedy", "qp_greedy"):
            for c in candidates:
                if c.branch_id == anchor:
                    return c.refined_sql
        return candidates[0].refined_sql

    clusters: Dict[str, List[CandidateResult]] = defaultdict(list)
    for c in valid:
        clusters[c.exec_result_hash].append(c)

    def _cluster_key(items: List[CandidateResult]):
        w_sum = round(sum(BRANCH_WEIGHTS_V2.get(x.branch_id, 1.0) for x in items), 4)
        all_ref = all(x.was_refined for x in items)
        adj = round(w_sum - (0.25 if all_ref else 0.0), 4)
        is_ok = 1 if any(x.exec_status == "OK" for x in items) else 0
        has_dcg = 1 if any(x.branch_id == "dc_greedy" for x in items) else 0
        has_qpg = 1 if any(x.branch_id == "qp_greedy" for x in items) else 0
        avg_ms = sum(x.exec_time_ms for x in items) / len(items)
        min_len = min(len(x.refined_sql) for x in items)
        return (is_ok, adj, w_sum, has_dcg, has_qpg, -avg_ms, -min_len)

    best_cluster = max(clusters.values(), key=_cluster_key)
    rep = min(
        best_cluster,
        key=lambda x: (
            1 if x.was_refined else 0,
            0 if x.branch_id.startswith(("dc_", "qp_")) else 1,
            len(x.refined_sql),
            x.exec_time_ms,
        ),
    )
    return rep.refined_sql


def generate_7_candidates_v2_for_item(
    q_idx: int,
    item: dict,
    preproc: MSchemaPreprocessor,
    pool: MultiVLLMPoolClient,
    db_dir: Path,
    k_shot: int = 3,
    reuse_candidates: Optional[Dict[str, dict]] = None,
    think_max_tokens: int = 1536,
) -> dict:
    """
    1-Wave 7-Candidate Generator v2 (100% Shared Prefix, 100% parallel):
      1. dc_greedy    (thinking=True,  T=0.0, max_tok=1536, w=1.0)
      2. dc_sample_1  (thinking=True,  T=0.6, max_tok=1536, w=1.0)
      3. dc_sample_2  (thinking=True,  T=0.6, max_tok=1536, w=1.0)
      4. qp_greedy    (thinking=True,  T=0.0, max_tok=1536, w=1.0)
      5. qp_sample_1  (thinking=True,  T=0.6, max_tok=1536, w=1.0)
      6. pot_sample   (thinking=False, T=0.2, max_tok=768,  w=0.5)
      7. cte_prefix   (thinking=False, T=0.2, max_tok=768,  w=0.5, prefill="```sql\\nWITH ")

    If `reuse_candidates` provides already-refined CandidateResult dicts for some branch_ids,
    only the missing branches are generated & refined.
    """
    db_id = item["db_id"]
    canon_db = preproc.tables_by_id[db_id]
    db_path = db_dir / db_id / f"{db_id}.sqlite"
    reuse_map = reuse_candidates or {}

    shared_prefix, _, _ = build_shared_prefix(preproc, item, k_shot=k_shot)

    def _call_slot(
        slot_name: str,
        user_text: str,
        temp: float,
        max_tok: int,
        n: int,
        thinking: bool,
        prefill: Optional[str] = None,
    ):
        t0 = time.time()
        msgs = [
            {"role": "system", "content": STRICT_VLLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        if prefill is not None:
            msgs.append({"role": "assistant", "content": prefill})
            outs = pool.chat_complete(
                msgs,
                affinity_key=q_idx,
                temperature=temp,
                max_tokens=max_tok,
                n=n,
                enable_thinking=False,
                continue_final_message=True,
                add_generation_prompt=False,
            )
            outs = [(prefill + txt, pt, ct) for (txt, pt, ct) in outs]
        else:
            outs = pool.chat_complete(
                msgs,
                affinity_key=q_idx,
                temperature=temp,
                max_tokens=max_tok,
                n=n,
                enable_thinking=thinking,
            )
        lat = round(time.time() - t0, 2)
        return slot_name, user_text, outs, lat

    # Determine which slots need fresh generation
    call_specs = []
    if "dc_greedy" not in reuse_map:
        call_specs.append(("dc_greedy", shared_prefix + "\n\n" + SUFFIX_DC, 0.0, think_max_tokens, 1, True, None))

    need_dc1 = "dc_sample_1" not in reuse_map
    need_dc2 = "dc_sample_2" not in reuse_map
    if need_dc1 and need_dc2:
        call_specs.append(("dc_sample_pair", shared_prefix + "\n\n" + SUFFIX_DC, 0.6, think_max_tokens, 2, True, None))
    elif need_dc1:
        call_specs.append(("dc_sample_1", shared_prefix + "\n\n" + SUFFIX_DC, 0.6, think_max_tokens, 1, True, None))
    elif need_dc2:
        call_specs.append(("dc_sample_2", shared_prefix + "\n\n" + SUFFIX_DC, 0.6, think_max_tokens, 1, True, None))

    if "qp_greedy" not in reuse_map:
        call_specs.append(("qp_greedy", shared_prefix + "\n\n" + SUFFIX_QP, 0.0, think_max_tokens, 1, True, None))
    if "qp_sample_1" not in reuse_map:
        call_specs.append(("qp_sample_1", shared_prefix + "\n\n" + SUFFIX_QP, 0.6, think_max_tokens, 1, True, None))
    if "pot_sample" not in reuse_map:
        call_specs.append(("pot_sample", shared_prefix + "\n\n" + SUFFIX_POT, 0.2, 768, 1, False, None))
    if "pot_sample_2" not in reuse_map:
        call_specs.append(("pot_sample_2", shared_prefix + "\n\n" + SUFFIX_POT, 0.6, 768, 1, False, None))

    new_raw = {}
    if call_specs:
        with ThreadPoolExecutor(max_workers=len(call_specs)) as ex:
            futs = [ex.submit(_call_slot, *sp) for sp in call_specs]
            for fut in futs:
                sname, utxt, outs, lat = fut.result()
                if sname == "dc_sample_pair":
                    new_raw["dc_sample_1"] = (utxt, outs[0], lat)
                    new_raw["dc_sample_2"] = (utxt, outs[1], lat)
                else:
                    new_raw[sname] = (utxt, outs[0], lat)

    def _finalize_new(bid: str) -> CandidateResult:
        utxt, (raw_txt, pt, ct), lat = new_raw[bid]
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
            timeout=EXEC_TIMEOUT_S,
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

    cands_map: Dict[str, CandidateResult] = {}
    for bid, cdict in reuse_map.items():
        if bid in BRANCH_ORDER_V2:
            c2 = dict(cdict)
            c2["branch_id"] = bid
            cands_map[bid] = CandidateResult(**c2)

    if new_raw:
        with ThreadPoolExecutor(max_workers=min(4, len(new_raw))) as ex:
            futs = [ex.submit(_finalize_new, bid) for bid in new_raw]
            for fut in futs:
                c = fut.result()
                cands_map[c.branch_id] = c

    candidates = [cands_map[bid] for bid in BRANCH_ORDER_V2]
    maj_sql = weighted_majority_vote_v2(candidates)
    return {
        "question_id": q_idx,
        "db_id": db_id,
        "question": item["question"],
        "gold_sql": item["query"],
        "candidates": [asdict(c) for c in candidates],
        "maj_selected_sql": maj_sql,
    }
