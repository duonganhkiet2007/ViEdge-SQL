"""SQL post-processing and identifier canonicalization for ViText2SQL."""
import re
from typing import Dict, Optional

# "vitext2sql" (default, original behaviour) | "bird".
# BIRD is scored by execution only and its identifiers contain spaces / parentheses / hyphens
# (e.g. `Free Meal Count (K-12)`), so the Spider-EM rewriting below (unquoting backticks,
# lower-casing, dropping SELECT aliases) must be skipped: it turns valid SQL into syntax errors.
SQL_NORMALIZE_MODE = "vitext2sql"


def set_sql_normalize_mode(mode: str) -> None:
    global SQL_NORMALIZE_MODE
    if mode not in ("vitext2sql", "bird"):
        raise ValueError(f"unknown SQL normalize mode: {mode}")
    SQL_NORMALIZE_MODE = mode


def extract_sql_from_response(text: str) -> str:
    """Extract clean single-line SQL query from raw LLM completion."""
    if not text:
        return "SELECT 1"

    # Remove <think>...</think> blocks if any
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # Extract from ```sql ... ``` or ``` ... ``` fenced block if present
    fenced = re.findall(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        # Pick the block that starts with SELECT / WITH or the last block
        chosen = fenced[0].strip()
        for blk in fenced:
            if re.match(r"^\s*(select|with)\b", blk.strip(), flags=re.IGNORECASE):
                chosen = blk.strip()
                break
        text = chosen

    # Strip leading prefixes like "SQL:", "Answer:", "A:", "Query:"
    text = re.sub(r"^\s*(sql\s*query|sqlite\s*query|sql|query|answer|trả\s*lời|a)\s*:\s*", "", text, flags=re.IGNORECASE).strip()

    # Strip SQL comments (-- ... and /* ... */)
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    lines = []
    for line in text.splitlines():
        line_no_comment = re.sub(r"--.*$", "", line).strip()
        if line_no_comment:
            lines.append(line_no_comment)
    text = " ".join(lines).strip()

    # If the model prepended prose before SELECT, find first SELECT / WITH
    m = re.search(r"\b(select|with)\b.*", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        text = m.group(0).strip()

    # Stop at first semicolon
    if ";" in text:
        text = text.split(";", 1)[0].strip()

    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "SELECT 1"


def normalize_sql_for_vitext2sql(raw_response: str, canon_db: Optional[dict] = None) -> str:
    """
    Clean LLM SQL output so it is both valid SQLite SQL and compatible with Spider's AST parser:
    1. Unquote backticks/brackets/double-quotes when they wrap known Vietnamese table/column names.
    2. Normalize remaining string literals to double quotes (as expected by Spider process_sql.py & SQLite).
    3. Map raw space-separated Vietnamese table/column names if the model omitted underscores.
    4. Normalize INNER JOIN -> JOIN for Spider EM parser compatibility.
    """
    sql = extract_sql_from_response(raw_response)
    if not canon_db or SQL_NORMALIZE_MODE == "bird":
        return sql

    known_idents = set(t.lower() for t in canon_db["table_names_original"])
    raw_to_canon = {}
    for rt, ct in zip(canon_db.get("table_names_raw_vi", []), canon_db["table_names_original"]):
        raw_to_canon[rt.lower()] = ct
        known_idents.add(ct.lower())
    for (_, rc), (_, cc) in zip(
        canon_db.get("column_names_raw_vi", [])[1:], canon_db["column_names_original"][1:]
    ):
        raw_to_canon[rc.lower()] = cc
        known_idents.add(cc.lower())

    # 1. Unquote `ident` and [ident] unconditionally (SQLite identifier quotes, never string literals)
    def _unquote_bt(m):
        inner = m.group(1).strip()
        low = inner.lower()
        if low in raw_to_canon:
            return raw_to_canon[low]
        return inner

    sql = re.sub(r"`([^`]+)`", _unquote_bt, sql)
    sql = re.sub(r"\[([^\]]+)\]", _unquote_bt, sql)

    # 2. Distinguish double-quoted identifiers ("kiến_trúc_sư") vs string literals ("female")
    def _handle_dquote(m):
        inner = m.group(1)
        low = inner.strip().lower()
        # Check if preceded by comparison operator (=, !=, <>, LIKE, IN) -> keep as literal!
        prefix = sql[: m.start()].rstrip().lower()
        if re.search(r"(=|!=|<>|\blike|\bin\s*\(|\bbetween|\band)\s*$", prefix):
            return f'"{inner}"'
        if low in known_idents:
            return low
        if low in raw_to_canon:
            return raw_to_canon[low]
        return f'"{inner}"'

    sql = re.sub(r'"([^"]*)"', _handle_dquote, sql)

    # 3. Mask single-quoted and remaining double-quoted string literals, normalize SQL outside literals
    literals = []

    def _mask_lit(m):
        idx = len(literals)
        raw_q = m.group(0)
        inner = raw_q[1:-1].replace('"', "")
        literals.append(f'"{inner}"')
        return f" __strlit_{idx}__ "

    sql = re.sub(r"'[^']*'|\"[^\"]*\"", _mask_lit, sql)

    # Normalize INNER JOIN -> JOIN
    sql = re.sub(r"\binner\s+join\b", "join", sql, flags=re.IGNORECASE)

    # Remove column aliases in SELECT clause (e.g. COUNT(*) AS total_cnt -> COUNT(*)) before FROM
    # because Spider's process_sql.py only supports AS on table names!
    # Skip for CTEs (WITH ... AS (...)) because the outer SELECT references CTE column aliases.
    if not re.match(r"^\s*with\b", sql, flags=re.IGNORECASE):
        m_from = re.search(r"\bfrom\b", sql, flags=re.IGNORECASE)
        if m_from:
            sel_part = sql[: m_from.start()]
            rest_part = sql[m_from.start() :]
            sel_part = re.sub(r"\bas\s+[a-zA-Z0-9_à-ỹÀ-Ỹ]+\b(?=\s*(?:,|$))", "", sel_part, flags=re.IGNORECASE)
            sql = sel_part + " " + rest_part

    # Map multi-word unquoted Vietnamese names if LLM wrote spaces instead of underscores
    multi_pairs = [(rk, cc) for rk, cc in raw_to_canon.items() if " " in rk and rk != cc]
    multi_pairs.sort(key=lambda x: (-len(x[0].split()), -len(x[0])))
    sql_low = sql.lower()
    for rk, cc in multi_pairs:
        sql_low = re.sub(r"(?<![.\w])" + re.escape(rk) + r"(?![.\w])", cc, sql_low)
    sql = sql_low

    # Restore string literals
    for idx, lit in enumerate(literals):
        sql = sql.replace(f"__strlit_{idx}__", lit)

    sql = re.sub(r"\s+", " ", sql).strip()
    return sql if sql else "SELECT 1"
