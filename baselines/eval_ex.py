"""Phần C: execution accuracy (EX) for ViText2SQL on vi_database.

Gold = official VinAI word-level query, prepared for vi_database (same Preparer as predictions).
Comparison = test-suite-sql-eval result_eq (bag semantics; ordered iff gold has ORDER BY; column
permutation allowed), DISTINCT removed on both sides unless --keep-distinct (test-suite default).
A prediction that errors or runs > 30 s is wrong.

Gold rules (from Ket_Qua/database/verify/gold_status.json, see verify_vi_db.py):
  gold_error      gold does not execute (dev 275, 276: ORDER BY before INTERSECT, also broken in Spider)
  ambiguous_name  gold uses a table name duplicated by the translation and means the other table (test: 6)
  --gold-error {exclude,wrong}   default exclude
  --ambiguous  {exclude,keep}    default exclude

Usage:
  python code/eval_ex.py --split dev --pred Ket_Qua/pred/pred_dev.sql --out Ket_Qua/eval/vir2_dev
  pred file: .sql (one query per line, gold order) or .jsonl ({"i": int, "sql": str} per line)
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from common import DATA, DB_OUT, VI_DB, load, string_values, vit_split, vit_tables
from sql_exec import Preparer, exec_match

sys.path.insert(0, str(DATA / "test-suite-sql-eval"))
from evaluation import Evaluator  # noqa: E402

HARD = ("easy", "medium", "hard", "extra")


def read_preds(path, n):
    path = Path(path)
    if path.suffix == ".jsonl":
        preds = [None] * n
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                preds[r["i"]] = r["sql"]
        missing = [i for i, p in enumerate(preds) if p is None]
        if missing:
            sys.exit(f"pred file misses {len(missing)} ids, first: {missing[:10]}")
        return preds
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if len(lines) != n:
        sys.exit(f"pred file has {len(lines)} lines, gold has {n}")
    return lines


def value_group(question, gold):
    vals = [v for v in string_values(gold) if v.strip()]
    if not vals:
        return "no_string_value"
    q = question.replace("_", " ").lower()
    return "value_kept" if all(v.lower() in q for v in vals) else "value_translated"


def _job(args):
    i, db, gold, pred, keep_distinct = args
    g, _ = PREP(gold, db)
    p, pfix = PREP(pred, db)
    r = exec_match(VI_DB / db / f"{db}.sqlite", g, p, keep_distinct=keep_distinct)
    r.update(i=i, gold_prepared=g, pred_prepared=p, pred_fixes=",".join(pfix))
    return r


def _init():
    global PREP
    PREP = Preparer(vit_tables("std"))


def pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold-error", default="exclude", choices=["exclude", "wrong"])
    ap.add_argument("--ambiguous", default="exclude", choices=["exclude", "keep"])
    ap.add_argument("--keep-distinct", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    gold = vit_split(a.split, "word")
    status = load(DB_OUT / "verify" / "gold_status.json")[a.split]
    preds = read_preds(a.pred, len(gold))
    ev = Evaluator()
    jobs = [(i, x["db_id"], x["query"], preds[i], a.keep_distinct) for i, x in enumerate(gold)]
    with Pool(a.workers, initializer=_init) as pool:
        res = pool.map(_job, jobs, chunksize=8)

    rows, n_excl = [], defaultdict(int)
    for x, r, st in zip(gold, res, status):
        i = r["i"]
        gs = st["status"]
        if gs == "gold_error" and a.gold_error == "exclude" or gs == "ambiguous_name" and a.ambiguous == "exclude":
            counted = False
            n_excl[gs] += 1
        else:
            counted = True
        rows.append(dict(
            i=i, db_id=x["db_id"], question=x["question"], hardness=ev.eval_hardness(x["sql"]),
            value_group=value_group(x["question"], x["query"]), gold_status=gs, counted=counted,
            gold=r["gold_prepared"], pred=preds[i], pred_prepared=r["pred_prepared"], pred_fixes=r["pred_fixes"],
            gold_ok=r["gold_ok"], pred_ok=r["pred_ok"], match=r["match"] if counted else None,
            gold_err=r["gold_err"] or "", pred_err=r["pred_err"] or ""))

    C = [r for r in rows if r["counted"]]
    summ = dict(
        split=a.split, pred_file=str(a.pred), n_total=len(rows), n_scored=len(C), excluded=dict(n_excl),
        rules=dict(gold_error=a.gold_error, ambiguous=a.ambiguous, keep_distinct=a.keep_distinct, timeout_s=30,
                   gold="VinAI word-level, prepared for vi_database (std names)",
                   compare="test-suite-sql-eval result_eq"),
        n_gold_executes=sum(r["gold_ok"] for r in C),
        EX=pct(sum(r["match"] for r in C), len(C)),
        ValidSQL=pct(sum(r["pred_ok"] for r in C), len(C)),
        EX_by_hardness={h: dict(n=len(g), EX=pct(sum(r["match"] for r in g), len(g)))
                        for h in HARD for g in [[r for r in C if r["hardness"] == h]]},
        EX_by_value_group={v: dict(n=len(g), EX=pct(sum(r["match"] for r in g), len(g)))
                           for v in ("value_kept", "value_translated", "no_string_value")
                           for g in [[r for r in C if r["value_group"] == v]]},
        pred_fixes_applied={k: sum(k in r["pred_fixes"].split(",") for r in C)
                            for k in ("spaced_name", "quoted_identifier", "quoted_odd_name")},
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
