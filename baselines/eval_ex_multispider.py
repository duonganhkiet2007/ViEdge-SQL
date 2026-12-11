"""EX on MultiSpider-VI dev (= Spider dev, 1034 questions, 20 databases), English or Vietnamese questions.

Same comparison as eval_ex.py / eval_ex_en.py (test-suite-sql-eval result_eq via sql_exec.exec_match, DISTINCT removed
unless --keep-distinct, 30 s timeout, an erroring prediction is wrong). Gold = the Spider dev query (MultiSpider keeps
it unchanged), run on Spider's English database. Every question is counted.

value_group (from the gold's string literals, case-insensitive, NFC):
  no_string_value   the gold has no non-empty string literal;
  value_translated  a literal that appears in the English question is missing from the Vietnamese one
                    (MultiSpider translated it: 'France' -> "nước Pháp", 'dog' -> 'chó');
  value_kept        otherwise.

Usage (from VIR2/): ../.venv/bin/python code/eval_ex_multispider.py --pred Ket_Qua/pred/<run>/pred_msdev.sql
                     --out Ket_Qua/eval/<run>_<system>_msdev
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, SPIDER, load  # noqa: E402
from eval_ex import HARD, pct, read_preds  # noqa: E402
from sql_exec import exec_match  # noqa: E402

sys.path.insert(0, str(SPIDER.parent / "test-suite-sql-eval"))
from evaluation import Evaluator  # noqa: E402

MULTISPIDER = DATA / "multispider_vi" / "with_english_value" / "dev_vi.json"
N = 1034


def _norm(s):
    return unicodedata.normalize("NFC", s or "").lower()


def literals(sql):
    return [x.strip("%").strip() for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", sql) for x in [a or b]
            if x.strip("%").strip()]


def value_group(sql, q_en, q_vi):
    L = literals(sql)
    if not L:
        return "no_string_value"
    if any(_norm(x) in _norm(q_en) and _norm(x) not in _norm(q_vi) for x in L):
        return "value_translated"
    return "value_kept"


def items():
    sp, ms = load(SPIDER / "dev.json"), load(MULTISPIDER)
    assert len(sp) == len(ms) == N
    out = []
    for i, (s, m) in enumerate(zip(sp, ms)):
        assert s["db_id"] == m["db_id"] and s["query"] == m["query"]
        out.append(dict(i=i, db_id=s["db_id"], question_en=s["question"], question_vi=m["question"], gold=s["query"],
                        sql=s["sql"], value_group=value_group(s["query"], s["question"], m["question"])))
    return out


def _job(args):
    i, db, gold, pred, keep_distinct = args
    r = exec_match(SPIDER / "database" / db / f"{db}.sqlite", gold, pred or "", keep_distinct=keep_distinct)
    r["i"] = i
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-distinct", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    its = items()
    preds = read_preds(a.pred, N)
    with Pool(a.workers) as pool:
        res = pool.map(_job, [(x["i"], x["db_id"], x["gold"], preds[x["i"]], a.keep_distinct) for x in its], chunksize=8)
    ev, rows = Evaluator(), []
    for x, r in zip(its, res):
        assert r["i"] == x["i"]
        rows.append(dict(i=x["i"], db_id=x["db_id"], question_en=x["question_en"], question_vi=x["question_vi"],
                         hardness=ev.eval_hardness(x["sql"]), value_group=x["value_group"], counted=True,
                         gold=x["gold"], pred=preds[x["i"]], gold_ok=r["gold_ok"], pred_ok=r["pred_ok"],
                         match=r["match"], gold_err=r["gold_err"] or "", pred_err=r["pred_err"] or ""))
    summ = dict(
        split="msdev", pred_file=str(a.pred), n=len(rows),
        rules=dict(keep_distinct=a.keep_distinct, timeout_s=30, gold="Spider dev query, Spider English database",
                   compare="test-suite-sql-eval result_eq"),
        n_gold_executes=sum(r["gold_ok"] for r in rows),
        EX=pct(sum(r["match"] for r in rows), len(rows)),
        ValidSQL=pct(sum(r["pred_ok"] for r in rows), len(rows)),
        EX_by_hardness={h: dict(n=len(g), EX=pct(sum(r["match"] for r in g), len(g)))
                        for h in HARD for g in [[r for r in rows if r["hardness"] == h]]},
        EX_by_value_group={v: dict(n=len(g), EX=pct(sum(r["match"] for r in g), len(g)))
                           for v in ("no_string_value", "value_kept", "value_translated")
                           for g in [[r for r in rows if r["value_group"] == v]]},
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
