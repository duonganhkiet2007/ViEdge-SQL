"""
Publication-grade Evaluator for ViText2SQL:
1. Official Spider Exact Set Match (EM) across Easy / Medium / Hard / Extra / All.
2. SQLite Execution Accuracy (EX) with query timeout, float rounding, and order-aware result-set comparison.
"""
import json
import math
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]  # repo root
sys.path.insert(0, str(ROOT / "third_party" / "spider"))  # git clone https://github.com/taoyds/spider

from process_sql import Schema, get_schema, get_sql
from evaluation import (
    Evaluator,
    build_foreign_key_map_from_json,
    build_valid_col_units,
    rebuild_sql_col,
    rebuild_sql_val,
)


def _norm_cell(v):
    if v is None:
        return ("N", "")
    if isinstance(v, bool):
        return ("N", "1" if v else "0")
    if isinstance(v, (int, float)):
        if math.isnan(v) or math.isinf(v):
            return ("F", str(v))
        return ("F", f"{round(float(v), 4):.4f}")
    s = str(v).strip()
    try:
        fv = float(s)
        if not (math.isnan(fv) or math.isinf(fv)):
            return ("F", f"{round(fv, 4):.4f}")
    except Exception:
        pass
    return ("S", s)


def _fix_sqlite_compound_order_limit(sql: str) -> str:
    """Wrap compound arms containing ORDER BY / LIMIT into subqueries so SQLite 3 executes Spider queries cleanly."""
    import re
    m = re.search(r"\b(intersect|union|except)\b", sql, flags=re.IGNORECASE)
    if not m:
        return sql
    depth = 0
    in_q = False
    q_ch = ""
    i = 0
    n = len(sql)
    parts = []
    ops = []
    last = 0
    while i < n:
        ch = sql[i]
        if in_q:
            if ch == q_ch:
                in_q = False
        elif ch in ("'", '"'):
            in_q = True
            q_ch = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            for op in ("intersect", "except", "union"):
                L = len(op)
                if sql[i : i + L].lower() == op and (i == 0 or not sql[i - 1].isalnum()) and (i + L == n or not sql[i + L].isalnum()):
                    parts.append(sql[last:i].strip())
                    ops.append(op.upper())
                    i += L
                    last = i
                    break
        i += 1
    parts.append(sql[last:].strip())
    if len(parts) <= 1:
        return sql
    if any(re.search(r"\b(order\s+by|limit)\b", p, flags=re.IGNORECASE) for p in parts):
        wrapped = [f"SELECT * FROM ({p})" for p in parts]
        out = wrapped[0]
        for op, w in zip(ops, wrapped[1:]):
            out = f"{out} {op} {w}"
        return out
    return sql


def execute_sqlite_with_timeout(db_path: str, sql: str, timeout_sec: float = 3.0):
    """Execute SQL on SQLite read-only with a strict wall-clock timeout."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout_sec

    def _progress():
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress, 10000)
    try:
        cur = conn.cursor()
        try:
            cur.execute(sql)
        except sqlite3.OperationalError as e:
            if "ORDER BY" in str(e) or "LIMIT" in str(e):
                cur.execute(_fix_sqlite_compound_order_limit(sql))
            else:
                raise
        rows = cur.fetchall()
        return True, rows, None
    except Exception as e:
        return False, None, str(e)
    finally:
        conn.close()


def results_equivalent(pred_rows: list, gold_rows: list, has_order_by: bool = False) -> bool:
    """Compare two SQL result sets with column-order tolerance (when col counts match) and float tolerance."""
    if len(pred_rows) != len(gold_rows):
        return False
    if len(gold_rows) == 0:
        return True

    n_cols_p = len(pred_rows[0])
    n_cols_g = len(gold_rows[0])
    if n_cols_p != n_cols_g:
        return False

    norm_p = [tuple(_norm_cell(c) for c in r) for r in pred_rows]
    norm_g = [tuple(_norm_cell(c) for c in r) for r in gold_rows]

    if has_order_by:
        if norm_p == norm_g:
            return True
    else:
        if Counter(norm_p) == Counter(norm_g):
            return True

    # Column-permutation invariance (standard in Spider test-suite-sql-eval when <= 6 cols)
    if 1 < n_cols_g <= 6 and len(gold_rows) <= 5000:
        from itertools import permutations

        # Quick filter: multiset of column multisets must match
        g_col_sigs = [Counter(r[c] for r in norm_g) for c in range(n_cols_g)]
        p_col_sigs = [Counter(r[c] for r in norm_p) for c in range(n_cols_p)]
        for perm in permutations(range(n_cols_p)):
            if all(p_col_sigs[perm[c]] == g_col_sigs[c] for c in range(n_cols_g)):
                perm_p = [tuple(r[perm[c]] for c in range(n_cols_g)) for r in norm_p]
                if has_order_by:
                    if perm_p == norm_g:
                        return True
                else:
                    if Counter(perm_p) == Counter(norm_g):
                        return True

    return False


class ViText2SQLEvaluator:
    def __init__(self, processed_dir: Path):
        self.processed_dir = Path(processed_dir)
        self.db_dir = self.processed_dir / "database"
        self.tables_file = self.processed_dir / "tables.json"
        self.kmaps = build_foreign_key_map_from_json(str(self.tables_file))
        self.schemas = {}
        with open(self.tables_file, encoding="utf-8") as f:
            self.tables_by_id = {x["db_id"]: x for x in json.load(f)}
        for db_id in self.tables_by_id:
            db_path = str(self.db_dir / db_id / f"{db_id}.sqlite")
            self.schemas[db_id] = Schema(get_schema(db_path))
        self.spider_eval = Evaluator()

    def evaluate_predictions(self, gold_items: List[dict], pred_sqls: List[str]) -> dict:
        assert len(gold_items) == len(pred_sqls), f"Mismatch {len(gold_items)} vs {len(pred_sqls)}"

        levels = ["easy", "medium", "hard", "extra", "all"]
        stats = {lv: {"count": 0, "em": 0, "ex": 0, "valid_sql": 0} for lv in levels}
        details = []

        for idx, (item, p_str) in enumerate(zip(gold_items, pred_sqls)):
            db_id = item["db_id"]
            g_str = item["query"]
            schema = self.schemas[db_id]
            kmap = self.kmaps[db_id]
            db_path = str(self.db_dir / db_id / f"{db_id}.sqlite")

            # Parse gold SQL for Spider hardness & EM
            g_sql = None
            try:
                g_sql = get_sql(schema, g_str)
                hardness = self.spider_eval.eval_hardness(g_sql)
                has_order_by = len(g_sql.get("orderBy", [])) > 0
            except Exception:
                hardness = "extra"
                has_order_by = "order by" in g_str.lower()

            # 1. Exact Set Match (EM)
            em = 0
            if g_sql is not None:
                try:
                    p_sql = get_sql(schema, p_str)
                    g_sql_em = rebuild_sql_col(
                        build_valid_col_units(g_sql["from"]["table_units"], schema),
                        rebuild_sql_val(get_sql(schema, g_str)),
                        kmap,
                    )
                    p_sql_em = rebuild_sql_col(
                        build_valid_col_units(p_sql["from"]["table_units"], schema),
                        rebuild_sql_val(p_sql),
                        kmap,
                    )
                    em = int(self.spider_eval.eval_exact_match(p_sql_em, g_sql_em))
                except Exception:
                    em = 0
            else:
                em = int(p_str.strip().lower() == g_str.strip().lower())

            # 2. Execution Accuracy (EX)
            p_ok, p_rows, p_err = execute_sqlite_with_timeout(db_path, p_str)
            g_ok, g_rows, g_err = execute_sqlite_with_timeout(db_path, g_str)
            ex = 0
            if p_ok and g_ok:
                ex = int(results_equivalent(p_rows, g_rows, has_order_by=has_order_by))

            for lv in (hardness, "all"):
                stats[lv]["count"] += 1
                stats[lv]["em"] += em
                stats[lv]["ex"] += ex
                stats[lv]["valid_sql"] += int(p_ok)

            details.append(
                {
                    "idx": idx,
                    "db_id": db_id,
                    "hardness": hardness,
                    "question": item["question"],
                    "gold_sql": g_str,
                    "pred_sql": p_str,
                    "em": em,
                    "ex": ex,
                    "valid_sql": int(p_ok),
                    "exec_error": p_err,
                }
            )

        summary = {}
        for lv in levels:
            cnt = stats[lv]["count"]
            summary[lv] = {
                "count": cnt,
                "em_count": stats[lv]["em"],
                "ex_count": stats[lv]["ex"],
                "valid_count": stats[lv]["valid_sql"],
                "EM": round(100.0 * stats[lv]["em"] / cnt, 2) if cnt else 0.0,
                "EX": round(100.0 * stats[lv]["ex"] / cnt, 2) if cnt else 0.0,
                "ValidSQL": round(100.0 * stats[lv]["valid_sql"] / cnt, 2) if cnt else 0.0,
            }

        return {"summary": summary, "details": details}
