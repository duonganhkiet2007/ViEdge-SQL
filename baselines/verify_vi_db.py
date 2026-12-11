"""Phần B: verify vi_database before any model is scored.

For every ViText2SQL question (train/dev/test):
  R_vi   = std-level gold (via Preparer) on vi_database
  R_sp   = paired Spider gold (Ket_Qua/database/pairs.json) on the original Spider database
  R_word = word-level gold (via Preparer) on vi_database
Checks R_word == R_sp and R_vi == R_word (bag / ordered semantics as test-suite, DISTINCT kept).

The GOLD used for scoring is the official VinAI word-level query (prepared for vi_database); the
std-level query from ViPERSQL is only checked for information (it is what ViR2 shows in its few-shot examples).
Questions whose gold uses a name that was duplicated by the translation (rename_collisions.json) or whose
gold does not execute are marked as excluded candidates; the scorer decides via --gold-error.

Writes Ket_Qua/database/verify/gold_status.json and <split>_gold_check.csv, prints a report.
"""
import csv
import json
from collections import Counter
from multiprocessing import Pool

from common import DB_OUT, SPIDER, SPLITS, VI_DB, load, string_values, vit_split, vit_tables
from sql_exec import Preparer, result_eq, run_sql

COLL = load(DB_OUT / "rename_collisions.json")
COLL_NAMES = {(c["db"], c["name"]) for c in COLL}


def err_category(msg):
    m = msg.lower()
    if "no such column" in m or "no such table" in m:
        return "unknown_name"
    if "ambiguous" in m:
        return "ambiguous_name"
    if "syntax error" in m or "incomplete input" in m:
        return "syntax_error"
    if "timeout" in m:
        return "timeout"
    return "other_error"


def check(args):
    split, i, db, std_q, word_q, sp_q, how = args
    vdb = VI_DB / db / f"{db}.sqlite"
    sdb = SPIDER / "database" / db / f"{db}.sqlite"
    pq, fixes = PREP(std_q, db)
    pw, wfix = PREP(word_q, db)
    vs, vr = run_sql(vdb, pq)
    ss, sr = run_sql(sdb, sp_q)
    ws, wr = run_sql(vdb, pw)
    rec = dict(split=split, i=i, db_id=db, std_gold=std_q, prepared=pq, spider_gold=sp_q, pair=how,
               vi_ok=vs == "ok", vi_err="" if vs == "ok" else vr, spider_ok=ss == "ok",
               word_ok=ws == "ok", word_err="" if ws == "ok" else wr, word_fixes=",".join(wfix))
    order = "order by" in sp_q.lower()
    rec["vi_eq_spider"] = bool(vs == ss == "ok" and result_eq(sr, vr, order_matters=order))
    rec["word_eq_vi"] = bool(vs == ws == "ok" and result_eq(vr, wr, order_matters="order by" in pq.lower()))
    rec["std_values_differ_from_word"] = string_values(std_q) != string_values(word_q)
    rec["word_eq_spider"] = bool(ws == ss == "ok" and result_eq(sr, wr, order_matters=order))
    rec["uses_collided_name"] = any((db, n) in COLL_NAMES for n in set(pw.replace(".", " ").replace("(", " ").replace(")", " ").split()))
    if ws != "ok":
        rec["status"], rec["category"] = "gold_error", err_category(wr)
    elif rec["word_eq_spider"]:
        rec["status"], rec["category"] = "ok", ""
    elif rec["uses_collided_name"]:  # duplicated name resolves to the other table/column than Spider's
        rec["status"], rec["category"] = "ambiguous_name", "collision"
    else:
        rec["status"] = "mismatch_spider"
        if how == "position_only":
            rec["category"] = "gold_differs_from_spider"
        elif ss != "ok":
            rec["category"] = "spider_gold_error"
        else:
            rec["category"] = "other_mismatch"
    return rec


def init():
    global PREP
    PREP = Preparer(vit_tables("std"))


def main():
    pairs = load(DB_OUT / "pairs.json")
    vdir = DB_OUT / "verify"
    vdir.mkdir(exist_ok=True)
    status = {}
    with Pool(8, initializer=init) as pool:
        for s in SPLITS:
            std, word = vit_split(s, "std"), vit_split(s, "word")
            jobs = [(s, i, x["db_id"], x["query"], w["query"], pairs[s][i]["spider_query"], pairs[s][i]["how"])
                    for i, (x, w) in enumerate(zip(std, word))]
            recs = pool.map(check, jobs, chunksize=16)
            status[s] = [{k: r[k] for k in ("i", "db_id", "status", "category", "word_fixes")} for r in recs]
            with open(vdir / f"{s}_gold_check.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(recs[0]))
                w.writeheader()
                w.writerows(recs)
            n = len(recs)
            print(f"== {s}: n={n}")
            print(f"   GOLD (word-level, prepared) executes : {sum(r['word_ok'] for r in recs)}/{n}")
            print(f"   GOLD result == Spider gold result    : {sum(r['word_eq_spider'] for r in recs)}/{n}")
            print(f"   [info] std gold executes             : {sum(r['vi_ok'] for r in recs)}/{n}")
            print(f"   [info] std result == GOLD result     : {sum(r['word_eq_vi'] for r in recs)}/{n}")
            print(f"   [info] Preparer fixes on GOLD        : {dict(Counter(f for r in recs for f in r['word_fixes'].split(',') if f))}")
            print(f"   status   : {dict(Counter(r['status'] for r in recs))}")
            print(f"   category : {dict(Counter(r['category'] for r in recs if r['status'] != 'ok'))}")
    json.dump(status, open(vdir / "gold_status.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
