"""EX for the ENGLISH version of the ViText2SQL questions (the same questions in Spider's original English).

Same comparison as eval_ex.py (test-suite-sql-eval result_eq via sql_exec.exec_match, DISTINCT removed unless
--keep-distinct, 30 s timeout, an erroring prediction is wrong) and the SAME counted questions (ViText2SQL gold_error /
ambiguous_name excluded: dev 952, test 1902), so the English and Vietnamese scores are paired question by question.
Gold = the Spider query of the paired question (Ket_Qua/database/pairs.json), run on Spider's English database.

Also reports EX by the Spider file the question comes from: OmniSQL (and most open models) trained on Spider train,
so train_spider / train_others questions may have been seen in English; dev.json ones were not.

Usage (from VIR2/): ../.venv/bin/python code/eval_ex_en.py --split test --pred Ket_Qua/pred/<run>/pred_test.sql
                     --out Ket_Qua/eval/<run>_omnisql7b_test
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DB_OUT, SPIDER, load, spider_examples, vit_split  # noqa: E402
from eval_ex import HARD, pct, read_preds  # noqa: E402
from sql_exec import exec_match  # noqa: E402

sys.path.insert(0, str(SPIDER.parent / "test-suite-sql-eval"))
from evaluation import Evaluator  # noqa: E402


def _job(args):
    i, db, gold, pred, keep_distinct = args
    r = exec_match(SPIDER / "database" / db / f"{db}.sqlite", gold, pred or "", keep_distinct=keep_distinct)
    r["i"] = i
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-distinct", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    pairs = load(DB_OUT / "pairs.json")[a.split]
    spider = {x["_src"]: x for x in spider_examples()}
    word = vit_split(a.split, "word")
    status = load(DB_OUT / "verify" / "gold_status.json")[a.split]
    preds = read_preds(a.pred, len(pairs))
    jobs = [(p["i"], p["db_id"], p["spider_query"], preds[p["i"]], a.keep_distinct) for p in pairs]
    with Pool(a.workers) as pool:
        res = pool.map(_job, jobs, chunksize=8)

    ev, rows = Evaluator(), []
    for p, r, st, w in zip(pairs, res, status, word):
        counted = st["status"] not in ("gold_error", "ambiguous_name")
        rows.append(dict(i=p["i"], db_id=p["db_id"], question=spider[p["spider_src"]]["question"],
                         spider_file=p["spider_src"].split("#")[0], hardness=ev.eval_hardness(w["sql"]),
                         counted=counted, gold=p["spider_query"], pred=preds[p["i"]], gold_ok=r["gold_ok"],
                         pred_ok=r["pred_ok"], match=r["match"] if counted else None,
                         gold_err=r["gold_err"] or "", pred_err=r["pred_err"] or ""))
    C = [r for r in rows if r["counted"]]
    summ = dict(
        split=a.split, lang="en", pred_file=str(a.pred), n_total=len(rows), n_scored=len(C),
        rules=dict(keep_distinct=a.keep_distinct, timeout_s=30, gold="Spider original query, Spider English database",
                   compare="test-suite-sql-eval result_eq", counted="same questions as eval_ex.py"),
        n_gold_executes=sum(r["gold_ok"] for r in C),
        EX=pct(sum(r["match"] for r in C), len(C)),
        ValidSQL=pct(sum(r["pred_ok"] for r in C), len(C)),
        EX_by_hardness={h: dict(n=len(g), EX=pct(sum(r["match"] for r in g), len(g)))
                        for h in HARD for g in [[r for r in C if r["hardness"] == h]]},
        EX_by_spider_file={f: dict(n=len(g), EX=pct(sum(r["match"] for r in g), len(g)))
                           for f in ("train_spider.json", "train_others.json", "dev.json")
                           for g in [[r for r in C if r["spider_file"] == f]]},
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
