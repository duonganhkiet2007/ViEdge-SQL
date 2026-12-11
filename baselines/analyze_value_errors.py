"""How many wrong predictions are due to string values written in Vietnamese?

For every scored, wrong prediction (Ket_Qua/eval/<run>/per_question.csv):
  vi_literal     : a string literal in the prediction has Vietnamese diacritics, or is a word copied from the
                   question that exists nowhere in the database (e.g. "Nam" for "male");
  value_only     : plugging the gold's values into the prediction (test-suite-sql-eval
                   parse.get_all_preds_for_execution, max 200 alternatives) makes it correct, i.e. the rest of
                   the query was right and only the values were wrong.
Usage (from VIR2/): ../.venv/bin/python code/analyze_value_errors.py --run vir2_qwen35_test
"""
import argparse
import csv
import itertools
import json
import sqlite3
import sys
from collections import Counter
from functools import lru_cache

from common import DATA, OUT, VI_DB, VI_DIACRITIC, string_values
from sql_exec import exec_match, run_sql

sys.path.insert(0, str(DATA / "test-suite-sql-eval"))
from parse import get_all_preds_for_execution  # noqa: E402


@lru_cache(maxsize=None)
def db_text_values(db):
    con = sqlite3.connect(f"file:{VI_DB / db / f'{db}.sqlite'}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="ignore")
    vals = set()
    for (t,) in con.execute("select name from sqlite_master where type='table'"):
        cols = [r[1] for r in con.execute(f'pragma table_info("{t}")')]
        for c in cols:
            for (v,) in con.execute(f'select distinct "{c}" from "{t}" where typeof("{c}")=\'text\' limit 20000'):
                vals.add(v.strip().lower())
    return vals


def literal_kind(lit, question, db):
    if VI_DIACRITIC.search(lit):
        return "vi_diacritic"
    low = lit.strip().lower().strip("%")
    if low and low not in db_text_values(db) and not any(low in v for v in db_text_values(db)) \
            and low in question.replace("_", " ").lower():
        return "copied_from_question_not_in_db"
    return None


def value_only(db, gold, pred):
    try:
        _, alts = get_all_preds_for_execution(gold, pred)
    except Exception:
        return False
    path = VI_DB / db / f"{db}.sqlite"
    for alt in itertools.islice(alts, 200):
        if exec_match(path, gold, alt)["match"]:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(OUT / "eval" / a.run / "per_question.csv", encoding="utf-8")))
    C = [r for r in rows if r["counted"] == "True"]
    wrong = [r for r in C if r["match"] != "True"]
    out, stats = [], Counter()
    for r in wrong:
        lits = string_values(r["pred_prepared"])
        kinds = {k for k in (literal_kind(l, r["question"], r["db_id"]) for l in lits) if k}
        vi = bool(kinds)
        vo = r["pred_ok"] == "True" and value_only(r["db_id"], r["gold"], r["pred_prepared"])
        stats[("vi_literal" if vi else "no_vi_literal", "value_only" if vo else "other_error")] += 1
        out.append(dict(i=r["i"], db_id=r["db_id"], question=r["question"], pred=r["pred"], gold=r["gold"],
                        pred_literals=json.dumps(lits, ensure_ascii=False), vi_kinds=",".join(sorted(kinds)),
                        value_only=vo, pred_ok=r["pred_ok"]))
    n_vi = stats[("vi_literal", "value_only")] + stats[("vi_literal", "other_error")]
    n_vo = stats[("vi_literal", "value_only")] + stats[("no_vi_literal", "value_only")]
    print(f"{a.run}: scored {len(C)}, correct {len(C) - len(wrong)}, wrong {len(wrong)}")
    print(f"  wrong with a Vietnamese value in the prediction : {n_vi} ({100 * n_vi / len(wrong):.1f}% of wrong)")
    print(f"     of which correct once gold values plugged in  : {stats[('vi_literal', 'value_only')]}")
    print(f"  wrong only because of values (any language)     : {n_vo}")
    print(f"     without a Vietnamese value (case, wording...) : {stats[('no_vi_literal', 'value_only')]}")
    print(f"  EX if every value-only error were fixed          : {100 * (len(C) - len(wrong) + n_vo) / len(C):.2f}"
          f"  (now {100 * (len(C) - len(wrong)) / len(C):.2f})")
    print(f"  EX if only the Vietnamese-value errors were fixed: "
          f"{100 * (len(C) - len(wrong) + stats[('vi_literal', 'value_only')]) / len(C):.2f}")
    kinds = Counter(k for o in out for k in o["vi_kinds"].split(",") if k)
    print(f"  kinds of Vietnamese literal: {dict(kinds)}")
    with open(OUT / "eval" / a.run / "value_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
