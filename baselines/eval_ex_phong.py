"""EX / EM on ViText2SQL with the ViEdge-SQL team scorer (phongnh, dail_sql_vi/src/evaluator.py @ 2f4768b), the scorer
behind the ViEdge-SQL row and Table 4 of the paper, so that every row of Table 1 is scored the same way.

Team scorer (used unchanged, imported read-only from the team folder): all 954 dev / 1908 test questions count;
gold = team processed/{split}.json "query" run on the team's Vietnamese SQLite build (data/processed/database);
pred and gold executed with a 3 s timeout (a compound query with ORDER BY/LIMIT inside is retried wrapped in
sub-queries); equal when both run and the result multisets match (ordered if the gold has ORDER BY), cells rounded to
4 decimals, column permutation allowed up to 6 columns; DISTINCT is NOT removed; EM = Spider exact set match.

Baseline predictions were written for this repo's vi_database, whose SQL-safe names differ from the team build in 35
databases (e.g. "id_sê-ri_phim" vs id_sê_ri_phim, "100_mét" vs c_100_mét). Each prediction is therefore
  1. passed through this repo's Preparer (sql_exec.py: NFC, lower-case outside literals, spaced or quoted names ->
     vi_database names), exactly as eval_ex.py does before execution, then
  2. renamed name-by-name to the team build by position (table i / column j of the same database; outside string
     literals; a quoted identifier is replaced as a whole; names that map ambiguously are left alone).
The inverse of rescore_viedge.py. Nothing in the comparison itself is changed.

Usage (from VIR2/):
  ../.venv/bin/python code/eval_ex_phong.py --split dev --pred Ket_Qua/pred/zeroshot/pred_dev.sql --out Ket_Qua/eval_phong/zeroshot_dev
  --team-pred  the file is already in the team's names (one "SQL<TAB>db_id" per line, as the team writes it): no step 1-2.
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.dont_write_bytecode = True   # the team folder is read-only for us: never write __pycache__ there
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BARE_IDENT, canon, vit_tables  # noqa: E402
from eval_ex import read_preds  # noqa: E402
from sql_exec import Preparer, _segments  # noqa: E402

TEAM = Path(__file__).resolve().parents[1]   # repo root (team pipeline: src/, data/processed/, results/)
sys.path.insert(0, str(TEAM / "src"))
from evaluator import ViText2SQLEvaluator  # noqa: E402

PROCESSED = TEAM / "data" / "processed"
N = {"dev": 954, "test": 1908}


def nfc(s):
    return unicodedata.normalize("NFC", s.lower())


IDENT = re.compile(r"[^\W\d]\w*|\d\w*[^\W\d_]\w*")   # identifiers, incl. ones starting with a digit (100_mét)


SQL_WORDS = {"where", "join", "on", "group", "order", "limit", "inner", "left", "right", "outer", "cross", "natural",
             "union", "intersect", "except", "having", "using", "select", "from", "as", "and", "or", "not", "by"}


def name_maps():
    """per database: (table map, {(table, column): team column}, {name: team name} for names whose team name does not
    depend on the table, all in vi_database names -> team names; by position)"""
    theirs = {t["db_id"]: t for t in json.load(open(PROCESSED / "tables.json", encoding="utf-8"))}
    maps = {}
    for db, o in vit_tables("std").items():
        t = theirs[db]
        assert len(t["table_names_original"]) == len(o["table_names_original"]), db
        assert len(t["column_names_original"]) == len(o["column_names_original"]), db
        otab = [nfc(x) for x in o["table_names_original"]]
        tabs = dict(zip(otab, (nfc(x) for x in t["table_names_original"])))
        cols = {(otab[a[0]], nfc(a[1])): nfc(b[1])
                for a, b in zip(o["column_names_original"], t["column_names_original"]) if a[0] >= 0}
        targets = {}
        for a, b in list(tabs.items()) + [(c, b) for (_, c), b in cols.items()]:
            targets.setdefault(a, set()).add(b)
        simple = {a: next(iter(b)) for a, b in targets.items() if len(b) == 1}
        maps[db] = (tabs, cols, simple)
    return maps


def to_team(sql, maps):
    """rename identifiers of a prepared (vi_database) SQL to the team build. A name whose team name depends on its
    table is resolved from "alias.name" (alias -> table from FROM/JOIN anywhere in the query), from its position
    right after FROM/JOIN (a table), or, bare, from the only table of the query that has such a column."""
    tabs, cols, simple = maps
    toks = []   # (kind, text, name): kind "id" for identifiers (name = canonical), else "x"
    for kind, text in _segments(sql):
        if kind == "code":
            pos = 0
            for mm in IDENT.finditer(text):
                toks.append(("x", text[pos:mm.start()], None))
                toks.append(("id", mm.group(0), nfc(mm.group(0))))
                pos = mm.end()
            toks.append(("x", text[pos:], None))
        elif kind in ("dq", "bq") and canon(text[1:-1]).replace(" ", "_") in simple.keys() | tabs.keys() | {c for _, c in cols}:
            toks.append(("id", text, canon(text[1:-1]).replace(" ", "_")))
        else:
            toks.append(("x", text, None))
    ids = [i for i, t in enumerate(toks) if t[0] == "id"]
    alias = {}
    for k, i in enumerate(ids):
        if toks[i][2] in ("from", "join") and k + 1 < len(ids) and toks[ids[k + 1]][2] in tabs:
            tab = toks[ids[k + 1]][2]
            alias[tab] = tab
            if k + 3 < len(ids) and toks[ids[k + 2]][2] == "as":
                alias[toks[ids[k + 3]][2]] = tab
            elif k + 2 < len(ids) and toks[ids[k + 2]][2] not in SQL_WORDS and toks[ids[k + 2]][2] not in tabs \
                    and toks[ids[k + 1] + 1][1].strip() == "":      # alias without AS: "from khu_vực kv"
                alias[toks[ids[k + 2]][2]] = tab
    used = set(alias.values())
    depth, d = [], 0          # parenthesis depth of each identifier
    for i, t in enumerate(toks):
        if t[0] == "id":
            depth.append(d)
        else:
            d += t[1].count("(") - t[1].count(")")

    def scope_tables(k):
        """tables after FROM/JOIN in the SELECT block of identifier k (same depth, not across UNION/INTERSECT/EXCEPT)"""
        out, dk = set(), depth[k]
        for step in (-1, 1):
            j = k
            while 0 <= j < len(ids) and depth[j] >= dk:
                nm = toks[ids[j]][2]
                if depth[j] == dk:
                    if nm in ("union", "intersect", "except"):
                        break
                    if nm in ("from", "join") and j + 1 < len(ids) and toks[ids[j + 1]][2] in tabs:
                        out.add(toks[ids[j + 1]][2])
                j += step
        return out
    fmt = lambda name: name if BARE_IDENT.fullmatch(name) else f'"{name}"'  # noqa: E731
    n = 0
    for k, i in enumerate(ids):
        name = toks[i][2]
        prev_id = toks[ids[k - 1]][2] if k else None
        gap = toks[i - 1][1] if i else ""
        qualified = k and gap.strip() == "." and toks[i - 1][0] == "x"
        if name in simple:
            new = simple[name]
        elif prev_id in ("from", "join") and name in tabs:
            new = tabs[name]
        elif qualified and (alias.get(prev_id), name) in cols:
            new = cols[(alias[prev_id], name)]
        else:   # bare: tables of its own SELECT block first, then of the whole query
            c = {cols[(t, name)] for t in scope_tables(k) if (t, name) in cols}
            if len(c) != 1:
                c = {cols[(t, name)] for t in used if (t, name) in cols}
            new = c.pop() if len(c) == 1 else name
        if new != name:
            toks[i] = ("id", fmt(new), new)
            n += 1
    return "".join(t[1] for t in toks), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(N))
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--team-pred", action="store_true")
    a = ap.parse_args()

    items = json.load(open(PROCESSED / f"{a.split}.json", encoding="utf-8"))
    assert len(items) == N[a.split]
    renamed = 0
    if a.team_pred:
        lines = Path(a.pred).read_text(encoding="utf-8").rstrip("\n").split("\n")
        assert len(lines) == len(items), len(lines)
        preds = []
        for line, it in zip(lines, items):
            sql, db = line.rsplit("\t", 1)
            assert db == it["db_id"], (db, it["db_id"])
            preds.append(sql)
    else:
        raw = read_preds(a.pred, len(items))
        prep, maps, preds = Preparer(vit_tables("std")), name_maps(), []
        for sql, it in zip(raw, items):
            s, _ = prep(sql or "", it["db_id"])
            s, k = to_team(s, maps[it["db_id"]])
            renamed += k > 0
            preds.append(s)

    ev = ViText2SQLEvaluator(processed_dir=PROCESSED).evaluate_predictions(items, preds)
    s = ev["summary"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "db_id", "hardness", "em", "ex", "valid_sql", "pred_sql", "gold_sql", "exec_error"])
        w.writeheader()
        for d in ev["details"]:
            w.writerow({k: d[k] for k in w.fieldnames})
    summ = dict(split=a.split, pred_file=str(a.pred), team_pred=a.team_pred, n=len(items),
                n_renamed=renamed, scorer=str(TEAM / "src" / "evaluator.py"),
                EX=s["all"]["EX"], EM=s["all"]["EM"], ValidSQL=s["all"]["ValidSQL"], ex_count=s["all"]["ex_count"],
                by_hardness={k: s[k] for k in ("easy", "medium", "hard", "extra")})
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{out.name}: EX {summ['EX']} ({summ['ex_count']}/{len(items)})  EM {summ['EM']}  ValidSQL {summ['ValidSQL']}  renamed {renamed}")


if __name__ == "__main__":
    main()
