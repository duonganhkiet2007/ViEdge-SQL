"""Execution + comparison shared by verification and scoring.

Comparison logic is taken unchanged from taoyds/test-suite-sql-eval (exec_eval.result_eq, postprocess,
parse.remove_distinct, replace_cur_year). Execution is re-implemented because the test-suite version
(a) cannot interrupt a running sqlite query (asyncio.wait_for around a blocking call) and
(b) asserts on gold errors. Databases are opened read-only so a prediction cannot modify them.
"""
import re
import sqlite3
import sys
import time
import unicodedata

from common import BARE_IDENT, DATA, canon

sys.path.insert(0, str(DATA / "test-suite-sql-eval"))
from exec_eval import postprocess, replace_cur_year, result_eq  # noqa: E402
from parse import remove_distinct  # noqa: E402

TIMEOUT_S = 30.0


def run_sql(db_path, sql, timeout=TIMEOUT_S):
    """Return ("ok", rows) or ("err", message)."""
    if not sql or not sql.strip():
        return "err", "empty query"
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except Exception as e:  # pragma: no cover
        return "err", f"connect: {e}"
    con.text_factory = lambda b: b.decode(errors="ignore")
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
    try:
        rows = con.execute(replace_cur_year(sql)).fetchall()
        return "ok", rows
    except sqlite3.OperationalError as e:
        msg = str(e)
        return "err", ("timeout" if msg == "interrupted" else msg)
    except Exception as e:
        return "err", f"{type(e).__name__}: {e}"
    finally:
        con.close()


def _strip_distinct(sql):
    try:
        return remove_distinct(sql)
    except Exception:
        return sql


def exec_match(db_path, gold, pred, keep_distinct=False, gold_result=None):
    """Spider/test-suite execution match on one database.

    Returns dict(match, gold_ok, pred_ok, gold_err, pred_err).
    gold_result may pass a cached (status, rows) for the already-processed gold.
    """
    g, p = postprocess(gold), postprocess(pred or "")
    if not keep_distinct:
        g, p = _strip_distinct(g), _strip_distinct(p)
    order_matters = "order by" in g.lower()
    gs, gr = gold_result if gold_result is not None else run_sql(db_path, g)
    ps, pr = run_sql(db_path, p)
    out = dict(gold_ok=gs == "ok", pred_ok=ps == "ok",
               gold_err=None if gs == "ok" else gr, pred_err=None if ps == "ok" else pr)
    out["match"] = bool(out["gold_ok"] and out["pred_ok"] and result_eq(gr, pr, order_matters=order_matters))
    return out


# ---------------------------------------------------------------- prepare_sql
def _segments(sql):
    """Split into (kind, text) with kind in {'code', 'sq', 'dq', 'bq'}; quotes kept in text."""
    out, i, n, buf = [], 0, len(sql), []
    while i < n:
        ch = sql[i]
        if ch in "'\"`":
            if buf:
                out.append(("code", "".join(buf)))
                buf = []
            j = i + 1
            while j < n:
                if sql[j] == ch:
                    if j + 1 < n and sql[j + 1] == ch and ch != "`":  # doubled quote escape
                        j += 2
                        continue
                    break
                j += 1
            out.append(({"'": "sq", '"': "dq", "`": "bq"}[ch], sql[i:j + 1]))
            i = j + 1
        else:
            buf.append(ch)
            i += 1
    if buf:
        out.append(("code", "".join(buf)))
    return out


class Preparer:
    """Make a Vietnamese SQL runnable on vi_database (std-level names, lower-case).

    - NFC-normalise, lower-case everything outside string literals;
    - accept word-level names written with spaces (e.g. `id kiến_trúc_sư`) by rewriting them to the
      std-level form (`id_kiến_trúc_sư`), longest names first, never inside string literals;
    - a double-/back-quoted token that names a known table/column is treated as an identifier.
    Every change is reported so it can be logged.
    """

    def __init__(self, db_tables):
        self.names = {}
        for db, t in db_tables.items():
            ns = {canon(n) for n in t["table_names_original"]} | {canon(c[1]) for c in t["column_names_original"] if c[0] >= 0}
            # each "_" of a std name may be written as "_" or " " (word-level segmentation differs)
            multi = sorted((n for n in ns if "_" in n), key=len, reverse=True)
            pat = None
            if multi:
                alts = ["[ _]".join(re.escape(p) for p in n.split("_")) for n in multi]
                pat = re.compile(r"(?<!\w)(" + "|".join(alts) + r")(?!\w)")
            # names that are not bare SQL identifiers ("id_sê-ri_phim", "100_mét", "e-mail") must be quoted
            odd = sorted((n for n in ns if not BARE_IDENT.fullmatch(n)), key=len, reverse=True)
            qpat = re.compile(r'(?<![\w"])(' + "|".join(re.escape(n) for n in odd) + r')(?![\w"])') if odd else None
            self.names[db] = (ns, pat, qpat)

    def __call__(self, sql, db):
        ns, pat, qpat = self.names[db]
        fixes = []
        sql = unicodedata.normalize("NFC", sql or "").strip()
        parts = []
        for kind, text in _segments(sql):
            if kind == "code":
                low = canon(text)
                if pat is not None:
                    new = pat.sub(lambda m: m.group(1).replace(" ", "_") if " " in m.group(1) else m.group(1), low)
                    if new != low:
                        fixes.append("spaced_name")
                    low = new
                if qpat is not None:
                    new = qpat.sub(lambda m: '"' + m.group(1) + '"', low)
                    if new != low:
                        fixes.append("quoted_odd_name")
                    low = new
                parts.append(low)
            elif kind in ("dq", "bq"):
                inner = text[1:-1]
                key = canon(inner).replace(" ", "_")
                if key in ns:
                    if key != inner:
                        fixes.append("quoted_identifier")
                    parts.append('"' + key + '"')
                else:
                    parts.append(text)  # string literal, untouched
            else:
                parts.append(text)
        return "".join(parts), fixes
