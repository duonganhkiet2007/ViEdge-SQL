"""
Execution-Guided Multi-Turn Self-Refine for Vietnamese Text-to-SQL (Phase 2.2):
- Execution-guided 3-step repair prompt (CHASE-SQL)
- Multi-turn conversational continuation from original generation prompt (RSL-SQL + Prefix Caching)
- Gentle empty-result checking (DIN-SQL)
- Safety Guards: never degrade valid SQL into error; optional skeleton preservation & Value Index nearest hints.
"""
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.dail_pipeline import sql2skeleton
from src.llm_clients import LocalVLLMClient, STRICT_VLLM_SYSTEM_PROMPT
from src.mschema_preproc import MSchemaPreprocessor, normalized_lcs
from src.postprocess import normalize_sql_for_vitext2sql
from src.schema_linking import norm_vi_text, strip_accents


def execute_sqlite(sql: str, db_path: Path, timeout: float = 5.0) -> Tuple[str, str, List[tuple]]:
    """
    Execute SQLite query read-only with timeout.
    Returns (status, feedback, sample_rows) where status in {'HARD', 'SOFT', 'ZERO', 'PASS'}.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    t0 = time.time()
    conn.set_progress_handler(lambda: 1 if (time.time() - t0) > timeout else 0, 10000)
    try:
        cur = conn.cursor()
        rows = cur.execute(sql).fetchmany(50)
    except Exception as e:
        err_msg = str(e)
        if "interrupted" in err_msg.lower():
            err_msg = f"Execution timeout (> {timeout:.1f}s)"
        return "HARD", err_msg, []
    finally:
        conn.close()

    if not rows:
        return "SOFT", "Query executed without error but returned 0 rows ([]).", []
    if all(all(v is None for v in r) for r in rows):
        return "SOFT", f"Query executed without error but returned only NULL/None values: {rows[:3]}.", rows[:5]
    if rows == [(0,)]:
        return "ZERO", "Query returned [(0,)].", rows[:5]
    return "PASS", f"Returned {len(rows)}+ rows. Sample: {rows[:3]}", rows[:5]


def get_nearest_where_samples(
    sql: str,
    db_id: str,
    preproc: Optional[MSchemaPreprocessor],
    top_k: int = 5,
) -> str:
    """
    Extract string literals from SQL WHERE/HAVING clauses and retrieve top-k nearest real cell values
    from preproc.val_index[db_id] (Lexical LCS + BGE-M3 Semantic) so the model sees exact DB spellings.
    """
    if preproc is None or db_id not in preproc.val_index:
        return ""
    lits = [
        (a or b).strip().strip("%")
        for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', sql)
        if (a or b).strip()
    ]
    lits = [x for x in dict.fromkeys(lits) if 1 <= len(x) <= 60 and not x.isdigit()]
    if not lits:
        return ""

    vidx = preproc.val_index[db_id]
    entries = vidx.get("entries", [])
    sem_embs = vidx.get("sem_embs")
    sem_meta = vidx.get("sem_meta", [])
    db = preproc.tables_by_id[db_id]
    tabs_orig = db["table_names_original"]
    cols_orig = db["column_names_original"]

    lines = []
    for lit in lits[:4]:
        lit_acc = norm_vi_text(lit)
        lit_noacc = strip_accents(lit_acc)
        scored: Dict[Tuple[int, int, str], float] = {}

        # Lexical scan over DB entries
        for t_idx, c_idx, raw_v, v_acc, v_noacc, _ in entries:
            s = max(normalized_lcs(lit_acc, v_acc), normalized_lcs(lit_noacc, v_noacc) * 0.95)
            if lit_noacc in v_noacc or v_noacc in lit_noacc:
                s = max(s, 0.75)
            if s >= 0.45:
                scored[(t_idx, c_idx, raw_v)] = max(scored.get((t_idx, c_idx, raw_v), 0.0), s)

        # Semantic BGE-M3 scan over categorical index
        if sem_embs is not None and len(sem_meta) > 0:
            q_emb = preproc._encode_cached(lit)
            sims = np.dot(sem_embs, q_emb)
            for idx_k in np.argsort(-sims)[:top_k]:
                sim = float(sims[idx_k])
                if sim >= 0.42:
                    t_idx, c_idx, raw_v = sem_meta[idx_k]
                    scored[(t_idx, c_idx, raw_v)] = max(scored.get((t_idx, c_idx, raw_v), 0.0), sim)

        top_hits = sorted(scored.items(), key=lambda x: -x[1])[:top_k]
        if top_hits:
            fmt = ", ".join(
                f"{preproc.qident(tabs_orig[ti])}.{preproc.qident(cols_orig[ci][1])}='{rv}'" for (ti, ci, rv), _ in top_hits
            )
            lines.append(f'  Literal "{lit}" -> nearest DB values: [{fmt}]')

    if not lines:
        return ""
    return "### Nearest Actual Values in Database\n" + "\n".join(lines)


def _build_turn1_feedback(status: str, feedback: str, where_samples: str = "") -> str:
    if status == "HARD":
        return (
            "Your previous SQL query failed to execute on SQLite.\n\n"
            f"### Execution Feedback\nStatus: HARD_ERROR\nDetails: {feedback}\n\n"
            "### Procedure\n"
            "1. Review the Database Schema (exact table names, column names, aliases, and foreign keys) and the Question.\n"
            "2. Identify why the previous SQL caused the SQLite error above.\n"
            "3. Output ONLY the corrected executable SQLite query inside a single ```sql ... ``` code block."
        )
    # SOFT_EMPTY (Gentle DIN-SQL + CHASE-SQL 3-step)
    extra = f"\n\n{where_samples}" if where_samples else ""
    return (
        "Your previous SQL query executed without syntax errors, but returned an empty or all-NULL result.\n\n"
        f"### Execution Feedback\nStatus: SOFT_EMPTY\nDetails: {feedback}{extra}\n\n"
        "### Procedure\n"
        "1. Review the Database Schema, [Value Grounding], and the Question carefully.\n"
        "2. Check whether the empty result is caused by a wrong string literal/case, wrong column, wrong JOIN direction, "
        "or an over-restrictive WHERE condition.\n"
        "3. Be gentle: if the previous SQL is already logically faithful to the question and the database simply has no "
        "matching rows, return the EXACT original SQL unchanged. Do NOT delete valid WHERE filters just to force non-empty output.\n"
        "Output ONLY the final SQLite query inside a single ```sql ... ``` code block."
    )


def _build_followup_feedback(status: str, feedback: str) -> str:
    return (
        "Your revised SQL still failed to execute cleanly.\n\n"
        f"### New Execution Feedback\nStatus: {status}\nDetails: {feedback}\n\n"
        "Fix the remaining error without repeating the previous mistake. "
        "Output ONLY the corrected SQLite query inside a single ```sql ... ``` code block."
    )


def self_refine_one(
    sql_0: str,
    raw_resp_0: str,
    orig_prompt: str,
    db_id: str,
    db_path: Path,
    canon_db: dict,
    client: LocalVLLMClient,
    preproc: Optional[MSchemaPreprocessor] = None,
    enable_soft: bool = True,
    keep_skeleton_on_soft: bool = False,
    use_where_samples: bool = False,
    max_hard_turns: int = 2,
    max_soft_turns: int = 1,
    timeout: float = 5.0,
) -> dict:
    """
    Run execution-guided multi-turn Self-Refine continuing directly from the original prompt.
    Returns dict with final_sql, trigger_status, final_status, turns_used, changed, elapsed_sec.
    """
    t0 = time.time()
    status_0, feedback_0, _ = execute_sqlite(sql_0, db_path, timeout=timeout)

    if status_0 in ("PASS", "ZERO") or (status_0 == "SOFT" and not enable_soft):
        return {
            "final_sql": sql_0,
            "trigger_status": status_0,
            "final_status": status_0,
            "turns_used": 0,
            "changed": False,
            "elapsed_sec": round(time.time() - t0, 3),
        }

    max_turns = max_hard_turns if status_0 == "HARD" else max_soft_turns
    where_samples = (
        get_nearest_where_samples(sql_0, db_id, preproc, top_k=5)
        if (status_0 == "SOFT" and use_where_samples)
        else ""
    )

    messages = [
        {"role": "system", "content": client.system_prompt or STRICT_VLLM_SYSTEM_PROMPT},
        {"role": "user", "content": orig_prompt},
        {"role": "assistant", "content": raw_resp_0 or f"```sql\n{sql_0}\n```"},
        {"role": "user", "content": _build_turn1_feedback(status_0, feedback_0, where_samples)},
    ]

    best_sql = sql_0
    best_status = status_0
    curr_sql = sql_0
    skel_0 = sql2skeleton(sql_0, canon_db) if (status_0 == "SOFT" and keep_skeleton_on_soft) else None
    turns_used = 0

    for turn in range(max_turns):
        turns_used += 1
        resp = client.chat(messages, temperature=0.0, max_tokens=512)
        new_sql = normalize_sql_for_vitext2sql(resp, canon_db)
        messages.append({"role": "assistant", "content": resp})

        # Early stop if model agrees with previous SQL (Gentle consensus)
        if new_sql.strip().lower() == curr_sql.strip().lower():
            break

        new_status, new_feedback, _ = execute_sqlite(new_sql, db_path, timeout=timeout)
        curr_sql = new_sql

        # Safety Guards:
        if status_0 == "HARD":
            # Accept any improvement: PASS/ZERO/SOFT beats HARD
            if new_status != "HARD":
                best_sql, best_status = new_sql, new_status
                if new_status in ("PASS", "ZERO"):
                    break
        else:
            # status_0 == "SOFT": only accept if new_status is PASS (non-empty) and passes optional skeleton guard
            if new_status == "PASS":
                if keep_skeleton_on_soft and skel_0 is not None:
                    new_skel = sql2skeleton(new_sql, canon_db)
                    if new_skel == skel_0:
                        best_sql, best_status = new_sql, new_status
                else:
                    best_sql, best_status = new_sql, new_status
                break

        if turn < max_turns - 1:
            messages.append({"role": "user", "content": _build_followup_feedback(new_status, new_feedback)})

    return {
        "final_sql": best_sql,
        "trigger_status": status_0,
        "final_status": best_status,
        "turns_used": turns_used,
        "changed": best_sql.strip().lower() != sql_0.strip().lower(),
        "elapsed_sec": round(time.time() - t0, 3),
    }
