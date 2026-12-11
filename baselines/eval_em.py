"""Exact-set-match (EM) for ViText2SQL, Spider's official definition (test-suite-sql-eval, etype=match).

EM compares the parsed SQL clause by clause as sets (SELECT, FROM/JOIN, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT,
INTERSECT/UNION/EXCEPT, keywords); values are NOT compared (rebuild_sql_val), foreign-key-equivalent columns are
treated as equal (kmaps). Exactly what evaluation.py --etype match does for Spider, only:
  - schema = std-level ViText2SQL names (the names of vi_database, the ones every prediction uses),
    gold = the std-level gold query of the same question (ViPERSQL's std level = official word level with "_" for " ");
  - a trailing ";" is removed from the prediction (the Spider parser has no ";" token);
  - the same questions are counted as in eval_ex.py (gold_error / ambiguous_name excluded: dev 952, test 1902).
A prediction the Spider parser cannot read (e.g. a table alias without AS, a column alias "AS x", a function or
clause Spider does not cover) gets the empty SQL, i.e. EM = 0, as in the official script. --normalize rewrites a prediction
the parser cannot read (and only those) with sqlglot so the parser can read it (AS before table aliases, column aliases dropped).

Note: Evaluator.eval_exact_match removes items from the SQL dicts it compares, so the gold is deep-copied per call.
Usage (from VIR2/): ../.venv/bin/python code/eval_em.py --split test --runs zeroshot dicl vir2 cot macsql ...
"""
import argparse
import copy
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, DB_OUT, OUT, load, vit_split, vit_tables  # noqa: E402

sys.path.insert(0, str(DATA / "test-suite-sql-eval"))
from evaluation import (Evaluator, build_foreign_key_map, build_valid_col_units, rebuild_sql_col,  # noqa: E402
                        rebuild_sql_val)
from process_sql import Schema, get_sql  # noqa: E402

EMPTY = {"except": None, "from": {"conds": [], "table_units": []}, "groupBy": [], "having": [], "intersect": None,
         "limit": None, "orderBy": [], "select": [False, []], "union": None, "where": []}


def nfc(s):
    return unicodedata.normalize("NFC", s or "")


def normalize(sql, names):
    """Rewrite into the subset the Spider parser reads: explicit AS for table aliases, no column aliases.
    names = lower-cased table and column names of the database (a double-quoted token that is not one of them is a
    string value, as in Spider's own SQL)."""
    import sqlglot
    from sqlglot import exp

    def quoted(m):
        body = m.group(1)
        return m.group(0) if body.lower() in names else "'" + body.replace("'", "''") + "'"
    sql = re.sub(r'"([^"]*)"', quoted, sql)
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return sql
    for sel in tree.find_all(exp.Select):
        alias = {}
        for e in list(sel.expressions):
            if isinstance(e, exp.Alias):
                alias[e.alias.lower()] = e.this
                e.replace(e.this)
        if alias:   # ORDER BY / HAVING may use the alias: put the expression back
            for col in list(sel.find_all(exp.Column)):
                if not col.table and col.name.lower() in alias and col.find_ancestor(exp.Select) is sel \
                        and (col.find_ancestor(exp.Order) or col.find_ancestor(exp.Having)):
                    col.replace(alias[col.name.lower()].copy())
    out = tree.sql(dialect="sqlite")
    out = re.sub(r'"([^"]*)"', lambda m: m.group(1) if re.fullmatch(r"[^\W\d]\w*", m.group(1)) else m.group(0), out)
    out = out.replace("<>", "!=")
    return re.sub(r"\bNOT ([\w.]+(?:\([^()]*\))?) (IN|LIKE|BETWEEN)\b", r"\1 NOT \2", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--normalize", action="store_true")
    a = ap.parse_args()

    tables = vit_tables("std")
    schemas, kmaps = {}, {}
    for db, t in tables.items():
        cols = {}
        for ti, tn in enumerate(t["table_names_original"]):
            cols[nfc(tn).lower()] = [nfc(c).lower() for k, c in t["column_names_original"] if k == ti]
        schemas[db] = Schema(cols)
        kmaps[db] = build_foreign_key_map({**t, "table_names_original": [nfc(x) for x in t["table_names_original"]],
                                           "column_names_original": [[k, nfc(c)] for k, c in t["column_names_original"]]})
    names = {db: {nfc(x).lower() for x in t["table_names_original"]}
             | {nfc(c).lower() for _, c in t["column_names_original"]} for db, t in tables.items()}
    gold = vit_split(a.split, "std")
    hard = [ev_h for ev_h in (Evaluator().eval_hardness(x["sql"]) for x in vit_split(a.split, "word"))]
    status = load(DB_OUT / "verify" / "gold_status.json")[a.split]
    keep = [i for i, st in enumerate(status) if st["status"] not in ("gold_error", "ambiguous_name")]
    ev = Evaluator()

    def parsed(db, sql):
        s = get_sql(schemas[db], sql)
        s = rebuild_sql_val(s)
        return rebuild_sql_col(build_valid_col_units(s["from"]["table_units"], schemas[db]), s, kmaps[db])

    golds, gold_fail = {}, []
    for i in keep:
        try:
            golds[i] = parsed(gold[i]["db_id"], nfc(gold[i]["query"]))
        except Exception:
            gold_fail.append(i)
    tag = "em_norm" if a.normalize else "em"
    print(f"{a.split}: {len(keep)} questions counted, gold not parsable by Spider parser: {len(gold_fail)} "
          f"(counted as wrong for every run)")
    out = {}
    for run in a.runs:
        preds = (OUT / "pred" / run / f"pred_{a.split}.sql").read_text(encoding="utf-8").split("\n")
        hit, fail, by_h = 0, 0, Counter()
        n_h = Counter()
        for i in keep:
            p = nfc(preds[i]).strip().rstrip(";").strip()
            g = gold[i]
            h = hard[i]
            n_h[h] += 1
            try:
                try:
                    ps = parsed(g["db_id"], p)
                except Exception:
                    if not a.normalize:
                        raise
                    ps = parsed(g["db_id"], normalize(p, names[g["db_id"]]))   # only when the raw SQL fails
            except Exception:
                ps, fail = EMPTY, fail + 1
                ps = rebuild_sql_col(build_valid_col_units([], schemas[g["db_id"]]), rebuild_sql_val(ps),
                                     kmaps[g["db_id"]])
            ok = i in golds and ev.eval_exact_match(ps, copy.deepcopy(golds[i])) == 1   # it mutates its arguments
            hit += ok
            by_h[h] += ok
        n = len(keep)
        out[run] = dict(n=n, EM=round(100 * hit / n, 2), parse_fail=fail,
                        by_hardness={h: round(100 * by_h[h] / n_h[h], 2) for h in ("easy", "medium", "hard", "extra")})
        print(f"  {run:18s} EM {100 * hit / n:6.2f}  (pred not parsable: {fail:4d} = {100 * fail / n:5.1f}%)  "
              + "  ".join(f"{h} {out[run]['by_hardness'][h]:.1f}" for h in ("easy", "medium", "hard", "extra")))
    dst = OUT / "eval" / f"{tag}_{a.split}.json"
    json.dump(dict(gold_not_parsable=gold_fail, runs=out), open(dst, "w"), indent=1, ensure_ascii=False)
    print("->", dst)


if __name__ == "__main__":
    main()
