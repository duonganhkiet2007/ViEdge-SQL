"""
Phase 2.4: 3-Stage Hybrid Execution-Guided Pairwise Selector (Qwen3.5-9B / vLLM).
  Stage 1: Execution Normalization, Weighted Clustering & Cleanest Representative Selection (0-LLM)
  Stage 2: Fast-Path Consensus Gate (0-LLM)
  Stage 3: Position-Unbiased Pairwise Execution Judge (vLLM, enable_thinking=True, 2-way A/B & B/A)
"""
import hashlib
import json
import re
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from src.mschema_preproc import MSchemaPreprocessor, extract_regex_hints
from src.multi_vllm_pool import MultiVLLMPoolClient
from src.schema_linking import fk_steiner_closure

try:
    import sqlglot
    from sqlglot import exp as sg_exp
    HAS_SQLGLOT = True
except Exception:
    HAS_SQLGLOT = False

THINKING_PREFIXES = ("dc_", "qp_")

JUDGE_SYSTEM_PROMPT = (
    "You are an expert SQLite judge. Compare two candidate SQLite queries and their execution previews "
    "to decide which one more accurately answers the Vietnamese question. "
    "Keep your reasoning concise and ALWAYS end with exactly one line: "
    "Final Answer: [[A]] or Final Answer: [[B]]."
)


def is_thinking_branch(branch_id: str) -> bool:
    return any(branch_id.startswith(p) for p in THINKING_PREFIXES)


def branch_weight(branch_id: str) -> float:
    return 1.0 if is_thinking_branch(branch_id) else 0.5


def strip_sql_comments(sql: str) -> str:
    """Strip /* ... */ and -- ... SQL comments for clean presentation to the Judge."""
    s = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    s = re.sub(r"--[^\n]*", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def execute_and_preview(
    sql: str,
    db_path: Path,
    timeout: float = 10.0,
    max_preview_rows: int = 5,
    max_cell_chars: int = 50,
) -> dict:
    """
    Execute SQLite query read-only and return normalized hash + rich Execution Preview:
    {status, hash, cols, total_rows, total_rows_str, preview_rows, exec_time_ms}.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    t0 = time.time()
    conn.set_progress_handler(lambda: 1 if (time.time() - t0) > timeout else 0, 10000)
    try:
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(1001)
        elapsed_ms = round((time.time() - t0) * 1000.0, 2)
    except Exception as e:
        elapsed_ms = round((time.time() - t0) * 1000.0, 2)
        msg = str(e)
        st = "TIMEOUT" if "interrupted" in msg.lower() else "HARD_ERROR"
        return {
            "status": st,
            "hash": f"ERR:{st}",
            "cols": [],
            "total_rows": 0,
            "total_rows_str": "0",
            "preview_rows": [],
            "exec_time_ms": elapsed_ms,
        }
    finally:
        conn.close()

    if not rows:
        return {
            "status": "SOFT_EMPTY",
            "hash": "EMPTY:0",
            "cols": cols,
            "total_rows": 0,
            "total_rows_str": "0",
            "preview_rows": [],
            "exec_time_ms": elapsed_ms,
        }
    if all(all(v is None for v in r) for r in rows):
        return {
            "status": "SOFT_EMPTY",
            "hash": "EMPTY:NULL",
            "cols": cols,
            "total_rows": len(rows),
            "total_rows_str": f"{len(rows)} (all NULL)",
            "preview_rows": [tuple("NULL" for _ in r) for r in rows[:max_preview_rows]],
            "exec_time_ms": elapsed_ms,
        }

    total_rows_str = "1000+" if len(rows) > 1000 else str(len(rows))
    rows_for_hash = rows[:1000]

    # Canonical normalization for clustering
    norm_rows = []
    for r in rows_for_hash:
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

    # Truncated human-readable preview rows (up to 5)
    preview_rows = []
    for r in rows[:max_preview_rows]:
        pr = []
        for v in r:
            if v is None:
                pr.append("NULL")
            elif isinstance(v, float):
                pr.append(round(v, 4))
            else:
                sv = str(v)
                if len(sv) > max_cell_chars:
                    sv = sv[:max_cell_chars] + "..."
                pr.append(sv)
        preview_rows.append(pr)

    return {
        "status": "OK",
        "hash": h,
        "cols": cols,
        "total_rows": len(rows),
        "total_rows_str": total_rows_str,
        "preview_rows": preview_rows,
        "exec_time_ms": elapsed_ms,
    }


@dataclass
class ClusterInfo:
    cluster_idx: int
    exec_result_hash: str
    exec_status: str
    weighted_score: float
    member_branches: List[str]
    rep_sql: str
    rep_branch: str
    avg_exec_time_ms: float
    has_dc_greedy: bool
    has_qp_greedy: bool
    preview: dict = field(default_factory=dict)


def _select_cleanest_representative(members: List[dict]) -> dict:
    """
    Priority order for representative SQL inside a cluster:
      1. was_refined == False
      2. thinking=True > thinking=False
      3. Shortest whitespace-normalized SQL
      4. Fastest exec_time_ms, then anchor preference (dc_greedy -> qp_greedy)
    """
    def _rep_key(c: dict):
        was_ref = 1 if c.get("was_refined", False) else 0
        non_think = 0 if is_thinking_branch(c["branch_id"]) else 1
        sql_len = len(re.sub(r"\s+", " ", (c.get("refined_sql") or "").strip()))
        ms = float(c.get("exec_time_ms", 99999.0))
        anchor_rank = 0 if c["branch_id"] == "dc_greedy" else (1 if c["branch_id"] == "qp_greedy" else 2)
        return (was_ref, non_think, sql_len, ms, anchor_rank)

    return min(members, key=_rep_key)


def stage1_cluster_candidates(candidates: List[dict]) -> Tuple[List[ClusterInfo], Optional[str]]:
    """
    Stage 1 (0-LLM): Filter HARD_ERROR/TIMEOUT, cluster by exec_result_hash,
    compute weighted_score, select cleanest representative per cluster, sort descending.
    Returns (sorted_clusters, fallback_sql_if_empty).
    """
    valid = [c for c in candidates if c.get("exec_status") in ("OK", "SOFT_EMPTY")]
    if not valid:
        for anchor in ("dc_greedy", "qp_greedy"):
            for c in candidates:
                if c["branch_id"] == anchor:
                    return [], c["refined_sql"]
        return [], (candidates[0]["refined_sql"] if candidates else "")

    by_hash: Dict[str, List[dict]] = defaultdict(list)
    for c in valid:
        by_hash[c["exec_result_hash"]].append(c)

    clusters: List[ClusterInfo] = []
    for h, members in by_hash.items():
        w_score = round(sum(branch_weight(m["branch_id"]) for m in members), 4)
        st = "OK" if any(m["exec_status"] == "OK" for m in members) else "SOFT_EMPTY"
        rep = _select_cleanest_representative(members)
        avg_ms = round(sum(float(m.get("exec_time_ms", 0.0)) for m in members) / len(members), 2)
        bnames = [m["branch_id"] for m in members]
        clusters.append(
            ClusterInfo(
                cluster_idx=-1,
                exec_result_hash=h,
                exec_status=st,
                weighted_score=w_score,
                member_branches=bnames,
                rep_sql=rep["refined_sql"],
                rep_branch=rep["branch_id"],
                avg_exec_time_ms=avg_ms,
                has_dc_greedy=("dc_greedy" in bnames),
                has_qp_greedy=("qp_greedy" in bnames),
            )
        )

    clusters.sort(
        key=lambda cl: (
            cl.weighted_score,
            1 if cl.exec_status == "OK" else 0,
            1 if cl.has_dc_greedy else 0,
            1 if cl.has_qp_greedy else 0,
            -cl.avg_exec_time_ms,
            -len(cl.rep_sql),
        ),
        reverse=True,
    )
    for idx, cl in enumerate(clusters):
        cl.cluster_idx = idx
    return clusters, None


def build_relevant_mschema_for_clusters(
    preproc: MSchemaPreprocessor,
    db_id: str,
    question: str,
    sqls: List[str],
) -> Tuple[str, str]:
    """
    Build Relevant M-Schema (union of tables from Top-K cluster SQLs + Value Grounding + PK/FK bridge tables)
    and Value Grounding + Hint block (byte-identical Shared Prefix for all pairwise calls of this question).
    """
    meta = preproc.meta_by_db[db_id]
    db = preproc.tables_by_id[db_id]
    tabs_orig = db["table_names_original"]
    cols_orig = db["column_names_original"]
    tab_low_to_idx = {t.lower(): i for i, t in enumerate(tabs_orig)}

    hints = extract_regex_hints(question)
    col_values, _ = preproc.ground_values(db_id, question)
    seed_tables: Set[int] = {ti for ti, _ in col_values.keys()}

    for sql in sqls:
        if not sql:
            continue
        parsed_tabs = set()
        if HAS_SQLGLOT:
            try:
                tree = sqlglot.parse_one(sql, read="sqlite")
                for tbl in tree.find_all(sg_exp.Table):
                    tn = (tbl.name or "").strip().lower()
                    if tn in tab_low_to_idx:
                        parsed_tabs.add(tab_low_to_idx[tn])
            except Exception:
                pass
        if not parsed_tabs:
            sql_low = sql.lower()
            for t_low, ti in tab_low_to_idx.items():
                if re.search(r"(?<![a-z0-9_à-ỹ])" + re.escape(t_low) + r"(?![a-z0-9_à-ỹ])", sql_low):
                    parsed_tabs.add(ti)
        seed_tables |= parsed_tabs

    if not seed_tables:
        keep_tables = set(range(meta["num_tables"]))
    else:
        keep_tables = fk_steiner_closure(seed_tables, db)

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

    fk_lines = []
    for st, sc, tt, tc in meta["foreign_keys"]:
        if st in keep_tables and tt in keep_tables:
            fk_lines.append(f"{tabs_orig[st]}.{cols_orig[sc][1]} = {tabs_orig[tt]}.{cols_orig[tc][1]}")
    if fk_lines:
        m_lines.append("【Foreign keys】")
        m_lines.extend(fk_lines)
    relevant_mschema = "\n".join(m_lines)

    vg_parts = []
    if col_values:
        val_lines = []
        for (ti, ci), vals in list(col_values.items())[:8]:
            v_fmt = ", ".join(f"'{v}'" for v in vals[:3])
            val_lines.append(f"  {tabs_orig[ti]}.{cols_orig[ci][1]} = [{v_fmt}]")
        vg_parts.append("[Value Grounding]\n" + "\n".join(val_lines))
    if hints:
        vg_parts.append("[Hint]\n" + "\n".join(f"- {h}" for h in hints))
    vg_and_hint = "\n\n".join(vg_parts) if vg_parts else "(None)"

    return relevant_mschema, vg_and_hint


def build_judge_shared_prefix(relevant_mschema: str, vg_and_hint: str, question: str) -> str:
    return (
        "You are an expert SQLite judge. Given the database schema, value grounding, and a Vietnamese question, "
        "compare Candidate A and Candidate B (along with their execution previews) and decide which SQL query "
        "more accurately answers the question.\n\n"
        "Check carefully:\n"
        "1. Intent & Filtering: Does it satisfy all WHERE/HAVING conditions and exact values?\n"
        "2. Columns & Order: Does it return the exact requested columns in the right order (no extra/missing columns)?\n"
        "3. Duplicates & Edge Cases: Is DISTINCT needed or wrongly used? Are NULLs, JOIN types (INNER vs LEFT), "
        "and GROUP BY/ORDER BY/LIMIT handled properly?\n"
        "4. Execution Preview: Do the returned rows and row count make sense for the question?\n\n"
        f"### Relevant Schema\n{relevant_mschema}\n\n"
        f"### Value Grounding & Hint\n{vg_and_hint}\n\n"
        f"### Question\n{question}"
    )


def build_judge_pair_prompt(shared_prefix: str, cl_a: ClusterInfo, cl_b: ClusterInfo) -> str:
    sql_a = strip_sql_comments(cl_a.rep_sql)
    sql_b = strip_sql_comments(cl_b.rep_sql)
    pa = cl_a.preview
    pb = cl_b.preview
    rows_a = json.dumps(pa.get("preview_rows", []), ensure_ascii=False)
    rows_b = json.dumps(pb.get("preview_rows", []), ensure_ascii=False)
    cols_a = json.dumps(pa.get("cols", []), ensure_ascii=False)
    cols_b = json.dumps(pb.get("cols", []), ensure_ascii=False)
    return (
        f"{shared_prefix}\n\n"
        f"### Candidate A\n```sql\n{sql_a}\n```\n"
        f"Execution Preview A: Status={pa.get('status')} | Columns={cols_a} | Total Rows={pa.get('total_rows_str')}\n"
        f"Rows (up to 5): {rows_a}\n\n"
        f"### Candidate B\n```sql\n{sql_b}\n```\n"
        f"Execution Preview B: Status={pb.get('status')} | Columns={cols_b} | Total Rows={pb.get('total_rows_str')}\n"
        f"Rows (up to 5): {rows_b}\n\n"
        "Briefly compare the key differences, then end with exactly one line:\n"
        "Final Answer: [[A]] or Final Answer: [[B]]"
    )


def parse_judge_choice(raw_text: str) -> Optional[str]:
    """Strip <think>...</think> and regex-extract Final Answer: [[A]] or [[B]]."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
    matches = re.findall(r"Final\s+Answer\s*:\s*\[\[\s*(A|B)\s*\]\]", cleaned, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    # Mild fallback if model forgot double brackets
    matches2 = re.findall(r"Final\s+Answer\s*:\s*\*?\*?(A|B)\*?\*?\b", cleaned, flags=re.IGNORECASE)
    if matches2:
        return matches2[-1].upper()
    return None


def select_best_sql_for_record(
    rec: dict,
    preproc: MSchemaPreprocessor,
    pool: MultiVLLMPoolClient,
    db_dir: Path,
    gate_threshold: float = 4.0,
    top_k_clusters: int = 3,
    judge_max_tokens: int = 1024,
    judge_enable_thinking: bool = False,
    judge_weight: float = 0.75,
) -> dict:
    """
    Run 3-Stage Hybrid Execution-Guided Pairwise Selector on a single generator candidate record.
    """
    t0 = time.time()
    q_idx = int(rec["question_id"])
    db_id = rec["db_id"]
    question = rec["question"]
    candidates = rec["candidates"]
    db_path = db_dir / db_id / f"{db_id}.sqlite"

    # Stage 1: Clustering & Representative Selection (0-LLM)
    clusters, fallback_sql = stage1_cluster_candidates(candidates)
    if not clusters:
        return {
            "question_id": q_idx,
            "db_id": db_id,
            "selected_sql": fallback_sql,
            "maj_selected_sql": rec.get("maj_selected_sql", fallback_sql),
            "used_judge": False,
            "num_clusters": 0,
            "num_judge_calls": 0,
            "pairwise_scores": {},
            "selected_cluster_idx": -1,
            "latency_s": round(time.time() - t0, 3),
        }

    top1 = clusters[0]
    maj_sql = top1.rep_sql

    # Stage 2: Fast-Path Consensus Gate (0-LLM)
    if len(clusters) == 1 or (top1.exec_status == "OK" and top1.weighted_score >= gate_threshold):
        return {
            "question_id": q_idx,
            "db_id": db_id,
            "selected_sql": top1.rep_sql,
            "maj_selected_sql": maj_sql,
            "used_judge": False,
            "num_clusters": len(clusters),
            "num_judge_calls": 0,
            "pairwise_scores": {str(cl.cluster_idx): 0 for cl in clusters[:top_k_clusters]},
            "selected_cluster_idx": top1.cluster_idx,
            "latency_s": round(time.time() - t0, 3),
        }

    # Stage 3: Position-Unbiased Pairwise Execution Judge (vLLM)
    contenders = clusters[: min(top_k_clusters, len(clusters))]
    for cl in contenders:
        cl.preview = execute_and_preview(cl.rep_sql, db_path, timeout=10.0)

    rel_mschema, vg_and_hint = build_relevant_mschema_for_clusters(
        preproc, db_id, question, [cl.rep_sql for cl in contenders]
    )
    shared_prefix = build_judge_shared_prefix(rel_mschema, vg_and_hint, question)

    # Build all 2-way match calls for round-robin pairs (i < j)
    pairs = []
    match_jobs = []  # (pair_idx, direction, idx_a, idx_b, prompt)
    for i in range(len(contenders)):
        for j in range(i + 1, len(contenders)):
            p_idx = len(pairs)
            pairs.append((contenders[i].cluster_idx, contenders[j].cluster_idx))
            match_jobs.append((p_idx, "fwd", i, j, build_judge_pair_prompt(shared_prefix, contenders[i], contenders[j])))
            match_jobs.append((p_idx, "rev", j, i, build_judge_pair_prompt(shared_prefix, contenders[j], contenders[i])))

    def _run_judge_call(job):
        p_idx, direction, idx_a, idx_b, user_prompt = job
        msgs = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        raw_txt, pt, ct = pool.chat_complete(
            msgs,
            affinity_key=q_idx,
            temperature=0.0,
            max_tokens=judge_max_tokens,
            n=1,
            enable_thinking=judge_enable_thinking,
        )[0]
        choice = parse_judge_choice(raw_txt)
        return p_idx, direction, idx_a, idx_b, choice, pt, ct

    pair_results = defaultdict(dict)
    total_pt, total_ct = 0, 0
    parse_errors = 0
    with ThreadPoolExecutor(max_workers=len(match_jobs)) as ex:
        for p_idx, direction, idx_a, idx_b, choice, pt, ct in ex.map(_run_judge_call, match_jobs):
            total_pt += pt
            total_ct += ct
            if choice is None:
                parse_errors += 1
                winner_local = None
            else:
                winner_local = idx_a if choice == "A" else idx_b
            pair_results[p_idx][direction] = winner_local

    # Tally points: unanimous -> +2 / +0; split or parse error -> +1 / +1
    scores = {cl.cluster_idx: 0 for cl in contenders}
    pair_details = []
    for p_idx, (ci_id, cj_id) in enumerate(pairs):
        w_fwd = pair_results[p_idx].get("fwd")
        w_rev = pair_results[p_idx].get("rev")
        if w_fwd is not None and w_rev is not None and w_fwd == w_rev:
            win_cid = contenders[w_fwd].cluster_idx
            scores[win_cid] += 2
            outcome = f"unanimous:{win_cid}"
        else:
            scores[ci_id] += 1
            scores[cj_id] += 1
            outcome = f"tie({w_fwd},{w_rev})"
        pair_details.append({"pair": [ci_id, cj_id], "outcome": outcome})

    # Tie-breaking for champion:
    # Combine Stage-1 consensus prior (weighted_score) + Pairwise Judge score
    # so a noisy 1-vote outlier cannot flip a strong 3.5-vote consensus unless votes are close.
    champion = max(
        contenders,
        key=lambda cl: (
            round(cl.weighted_score + judge_weight * scores[cl.cluster_idx], 4),
            scores[cl.cluster_idx],
            cl.weighted_score,
            1 if cl.exec_status == "OK" else 0,
            1 if cl.has_dc_greedy else 0,
            1 if cl.has_qp_greedy else 0,
            -cl.avg_exec_time_ms,
        ),
    )

    return {
        "question_id": q_idx,
        "db_id": db_id,
        "selected_sql": champion.rep_sql,
        "maj_selected_sql": maj_sql,
        "used_judge": True,
        "num_clusters": len(clusters),
        "num_judge_calls": len(match_jobs),
        "parse_errors": parse_errors,
        "pairwise_scores": {str(k): v for k, v in scores.items()},
        "pair_details": pair_details,
        "cluster_weights": {str(cl.cluster_idx): cl.weighted_score for cl in contenders},
        "selected_cluster_idx": champion.cluster_idx,
        "judge_prompt_tokens": total_pt,
        "judge_completion_tokens": total_ct,
        "latency_s": round(time.time() - t0, 3),
    }


def _extract_normalized_select_cols(sql: str, preview_cols: List[str]) -> Tuple[int, Tuple[str, ...]]:
    """
    Extract normalized SELECT target names (stripping table aliases like `t1.`/`k.`)
    so `SELECT t1.name` and `SELECT name` are NOT treated as DIFF_COLS.
    """
    norm_cols: List[str] = []
    if HAS_SQLGLOT:
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
            sel = tree.find(sg_exp.Select)
            if sel is not None:
                for expr in sel.expressions:
                    s = expr.sql(dialect="sqlite").lower()
                    # strip leading table alias before dot (e.g. t1.col -> col)
                    s = re.sub(r"\b[a-z0-9_]+\.", "", s)
                    # strip trailing AS alias
                    s = re.sub(r"\s+as\s+[a-z0-9_à-ỹ]+$", "", s)
                    s = re.sub(r"\s+", " ", s).strip()
                    norm_cols.append(s)
        except Exception:
            pass
    if not norm_cols and preview_cols:
        norm_cols = [re.sub(r"\s+", " ", c.lower().strip()) for c in preview_cols]
    col_cnt = len(preview_cols) if preview_cols else len(norm_cols)
    return col_cnt, tuple(norm_cols)


def _has_top_level_distinct(sql: str) -> bool:
    if HAS_SQLGLOT:
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
            sel = tree.find(sg_exp.Select)
            if sel is not None:
                return bool(sel.args.get("distinct"))
        except Exception:
            pass
    return bool(re.match(r"^\s*select\s+distinct\b", sql.strip(), flags=re.IGNORECASE))


def classify_ast_diff(sql_a: str, preview_a: dict, sql_b: str, preview_b: dict) -> str:
    """
    Strict priority AST-Diff classifier between C_0 and C_1:
      1. DIFF_COLS: column count differs OR normalized column expressions differ (after stripping table aliases)
      2. DIFF_DISTINCT: same columns, but one uses DISTINCT and the other does not
      3. DIFF_LOGIC: fallback (WHERE/HAVING/JOIN/ORDER BY/LIMIT/CTE logic difference)
    """
    cnt_a, cols_a = _extract_normalized_select_cols(sql_a, preview_a.get("cols", []))
    cnt_b, cols_b = _extract_normalized_select_cols(sql_b, preview_b.get("cols", []))
    # Normalize COUNT(col) vs COUNT(*) so pure DISTINCT/filter diffs aren't misclassified as DIFF_COLS
    def _canon_col(c: str) -> str:
        c2 = re.sub(r"\bdistinct\s+", "", c)
        return re.sub(r"\bcount\s*\(\s*[a-z0-9_à-ỹ\*]+\s*\)", "count(*)", c2)

    canon_a = tuple(_canon_col(c) for c in cols_a)
    canon_b = tuple(_canon_col(c) for c in cols_b)
    if cnt_a != cnt_b or canon_a != canon_b:
        return "DIFF_COLS"
    if _has_top_level_distinct(sql_a) != _has_top_level_distinct(sql_b):
        return "DIFF_DISTINCT"
    return "DIFF_LOGIC"


def build_v3_diff_prompt(shared_prefix: str, cl_a: ClusterInfo, cl_b: ClusterInfo, diff_type: str) -> str:
    sql_a = strip_sql_comments(cl_a.rep_sql)
    sql_b = strip_sql_comments(cl_b.rep_sql)
    pa = cl_a.preview
    pb = cl_b.preview
    rows_a = json.dumps(pa.get("preview_rows", [])[:3], ensure_ascii=False)
    rows_b = json.dumps(pb.get("preview_rows", [])[:3], ensure_ascii=False)
    cols_a = json.dumps(pa.get("cols", []), ensure_ascii=False)
    cols_b = json.dumps(pb.get("cols", []), ensure_ascii=False)

    if diff_type == "DIFF_COLS":
        focus_instr = (
            "Focus specifically on the SELECT columns (exact columns requested, no extra/missing columns, right order). "
            "Do NOT write a long explanation. Output ONLY one line:\n"
            "Final Answer: [[A]] or Final Answer: [[B]]"
        )
    elif diff_type == "DIFF_DISTINCT":
        focus_instr = (
            "Focus specifically on whether duplicate rows should be removed with DISTINCT or kept, based on the Vietnamese question and the returned row counts. "
            "Do NOT write a long explanation. Output ONLY one line:\n"
            "Final Answer: [[A]] or Final Answer: [[B]]"
        )
    else:
        focus_instr = (
            "Focus on the key SQL logic difference (WHERE/HAVING conditions, JOIN type, GROUP BY, ORDER BY/LIMIT) and execution previews. "
            "Write 1-2 ultra-brief sentences comparing A vs B, then end with exactly one line:\n"
            "Final Answer: [[A]] or Final Answer: [[B]]"
        )

    return (
        f"{shared_prefix}\n\n"
        f"### Candidate A\n```sql\n{sql_a}\n```\n"
        f"Execution Preview A: Status={pa.get('status')} | Columns={cols_a} | Total Rows={pa.get('total_rows_str')}\n"
        f"Rows (up to 3): {rows_a}\n\n"
        f"### Candidate B\n```sql\n{sql_b}\n```\n"
        f"Execution Preview B: Status={pb.get('status')} | Columns={cols_b} | Total Rows={pb.get('total_rows_str')}\n"
        f"Rows (up to 3): {rows_b}\n\n"
        f"{focus_instr}"
    )


def select_best_sql_v3_for_record(
    rec: dict,
    preproc: MSchemaPreprocessor,
    pool: MultiVLLMPoolClient,
    db_dir: Path,
    margin_threshold: float = 1.0,
) -> dict:
    """
    Selector v3 (Training-Free, Domain-Agnostic, Single <15B Model):
      - Stage 1: Weighted Clustering + gentle -0.25 tie-break penalty when all members were refined (0-LLM).
      - Stage 2: Asymmetric Gate — skip LLM if len(clusters)==1 or (C_0 is OK and C_0.adj - C_1.adj > margin_threshold).
      - Stage 3: Focused AST-Diff 2-way Judge (C_0 vs C_1), enable_thinking=False,
                 max_tokens=64 (DIFF_COLS/DIFF_DISTINCT) or 384 (DIFF_LOGIC).
                 Asymmetric Override: flip to C_1 ONLY if C_1 wins 2-0 unanimously.
    """
    t0 = time.time()
    q_idx = int(rec["question_id"])
    db_id = rec["db_id"]
    question = rec["question"]
    candidates = rec["candidates"]
    db_path = db_dir / db_id / f"{db_id}.sqlite"

    clusters, fallback_sql = stage1_cluster_candidates(candidates)
    if not clusters:
        return {
            "question_id": q_idx,
            "db_id": db_id,
            "selected_sql": fallback_sql,
            "maj_selected_sql": rec.get("maj_selected_sql", fallback_sql),
            "used_judge": False,
            "diff_type": "NONE",
            "num_clusters": 0,
            "num_judge_calls": 0,
            "parse_errors": 0,
            "selected_cluster_idx": -1,
            "latency_s": round(time.time() - t0, 3),
        }

    # Re-rank clusters cleanly with gentle all-refined penalty (-0.25) & OK > SOFT_EMPTY
    by_hash_ref = defaultdict(list)
    for c in candidates:
        if c.get("exec_status") in ("OK", "SOFT_EMPTY"):
            by_hash_ref[c["exec_result_hash"]].append(bool(c.get("was_refined", False)))

    adj_scores: Dict[int, float] = {}
    for cl in clusters:
        all_ref = all(by_hash_ref.get(cl.exec_result_hash, [False]))
        adj_scores[cl.cluster_idx] = round(cl.weighted_score - (0.25 if all_ref else 0.0), 4)

    clusters.sort(
        key=lambda cl: (
            1 if cl.exec_status == "OK" else 0,
            adj_scores[cl.cluster_idx],
            cl.weighted_score,
            1 if cl.has_dc_greedy else 0,
            1 if cl.has_qp_greedy else 0,
            -cl.avg_exec_time_ms,
            -len(cl.rep_sql),
        ),
        reverse=True,
    )
    c0 = clusters[0]
    maj_sql = c0.rep_sql

    # Stage 2: Asymmetric Fast-Path Gate
    if len(clusters) == 1:
        return {
            "question_id": q_idx,
            "db_id": db_id,
            "selected_sql": c0.rep_sql,
            "maj_selected_sql": maj_sql,
            "used_judge": False,
            "diff_type": "SINGLE_CLUSTER",
            "num_clusters": 1,
            "num_judge_calls": 0,
            "parse_errors": 0,
            "selected_cluster_idx": c0.cluster_idx,
            "latency_s": round(time.time() - t0, 3),
        }

    c1 = clusters[1]
    margin = round(adj_scores[c0.cluster_idx] - adj_scores[c1.cluster_idx], 4)
    if c0.exec_status == "OK" and (c1.exec_status != "OK" or margin > margin_threshold):
        return {
            "question_id": q_idx,
            "db_id": db_id,
            "selected_sql": c0.rep_sql,
            "maj_selected_sql": maj_sql,
            "used_judge": False,
            "diff_type": "GATE_SKIP",
            "margin": margin,
            "num_clusters": len(clusters),
            "num_judge_calls": 0,
            "parse_errors": 0,
            "selected_cluster_idx": c0.cluster_idx,
            "latency_s": round(time.time() - t0, 3),
        }

    # Stage 3: Focused AST-Diff 2-way Judge (C_0 vs C_1)
    c0.preview = execute_and_preview(c0.rep_sql, db_path, timeout=10.0, max_preview_rows=3)
    c1.preview = execute_and_preview(c1.rep_sql, db_path, timeout=10.0, max_preview_rows=3)
    diff_type = classify_ast_diff(c0.rep_sql, c0.preview, c1.rep_sql, c1.preview)
    max_tok = 64 if diff_type in ("DIFF_COLS", "DIFF_DISTINCT") else 384

    rel_mschema, vg_and_hint = build_relevant_mschema_for_clusters(
        preproc, db_id, question, [c0.rep_sql, c1.rep_sql]
    )
    shared_prefix = build_judge_shared_prefix(rel_mschema, vg_and_hint, question)

    jobs = [
        ("fwd", c0, c1, build_v3_diff_prompt(shared_prefix, c0, c1, diff_type)),
        ("rev", c1, c0, build_v3_diff_prompt(shared_prefix, c1, c0, diff_type)),
    ]

    def _call(job):
        direction, ca, cb, prompt = job
        msgs = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        raw_txt, pt, ct = pool.chat_complete(
            msgs,
            affinity_key=q_idx,
            temperature=0.0,
            max_tokens=max_tok,
            n=1,
            enable_thinking=False,
        )[0]
        choice = parse_judge_choice(raw_txt)
        winner_cid = None if choice is None else (ca.cluster_idx if choice == "A" else cb.cluster_idx)
        return direction, winner_cid, pt, ct

    res_map = {}
    total_pt, total_ct, parse_errs = 0, 0, 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        for direction, winner_cid, pt, ct in ex.map(_call, jobs):
            res_map[direction] = winner_cid
            total_pt += pt
            total_ct += ct
            if winner_cid is None:
                parse_errs += 1

    # Asymmetric Override: flip to C_1 ONLY if C_1 wins 2-0 unanimously
    flipped = (res_map.get("fwd") == c1.cluster_idx and res_map.get("rev") == c1.cluster_idx)
    chosen = c1 if flipped else c0

    return {
        "question_id": q_idx,
        "db_id": db_id,
        "selected_sql": chosen.rep_sql,
        "maj_selected_sql": maj_sql,
        "used_judge": True,
        "diff_type": diff_type,
        "margin": margin,
        "flipped_to_c1": flipped,
        "num_clusters": len(clusters),
        "num_judge_calls": 2,
        "parse_errors": parse_errs,
        "selected_cluster_idx": chosen.cluster_idx,
        "judge_prompt_tokens": total_pt,
        "judge_completion_tokens": total_ct,
        "latency_s": round(time.time() - t0, 3),
    }
