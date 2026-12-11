#!/usr/bin/env python3
"""
BIRD execution accuracy for ViEdge-SQL candidate JSONL files (from run_bird.py).

EX follows the official BIRD evaluation: set(pred rows) == set(gold rows), full fetchall, 30 s timeout per
query (a timeout or error counts as wrong). Reported for the weighted Maj@7 answer, each branch before and
after Self-Refine, and the oracle (any of the 7 refined candidates correct), overall and per difficulty.

  python eval_bird.py --cands /path/cands_dev_en_s0of2.jsonl /path/cands_dev_en_s1of2.jsonl --set dev_en
"""
import argparse
import json
import sqlite3
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRANCHES = ["dc_greedy", "dc_sample_1", "dc_sample_2", "qp_greedy", "qp_sample_1", "pot_sample", "pot_sample_2"]
LEVELS = ["simple", "moderate", "challenging"]
DB_DIR = None
TIMEOUT = 30.0


def run_sql(sql, db_id):
    """frozenset of result rows, or None on error / timeout."""
    conn = sqlite3.connect(f"file:{DB_DIR / db_id / (db_id + '.sqlite')}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    t0 = time.time()
    conn.set_progress_handler(lambda: 1 if time.time() - t0 > TIMEOUT else 0, 10000)
    try:
        return frozenset(conn.execute(sql).fetchall())
    except Exception:
        return None
    finally:
        conn.close()


def judge(job):
    """job = (key, db_id, gold_sql, [pred_sql, ...]) -> (key, gold_ok, [ex, ...])"""
    key, db_id, gold, preds = job
    g = run_sql(gold, db_id)
    if g is None:
        return key, False, [0] * len(preds)
    cache = {}
    out = []
    for p in preds:
        p_norm = p.strip()
        if p_norm not in cache:
            r = run_sql(p_norm, db_id)
            cache[p_norm] = int(r is not None and r == g)
        out.append(cache[p_norm])
    return key, True, out


def init(db_dir, timeout):
    global DB_DIR, TIMEOUT
    DB_DIR, TIMEOUT = Path(db_dir), timeout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--set", required=True, help="dev_en | en300 | vi300 (to check every question is present)")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--db-dir", default="/data/work/kietda/local/NCKH/data/BIRD_dev/dev_20240627/dev_databases")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="", help="metrics json (default: next to the first cands file)")
    args = ap.parse_args()

    items = json.load(open(Path(args.data_dir) / f"{args.set}.json", encoding="utf-8"))
    recs = {}
    for p in args.cands:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                recs[r["question_id"]] = r
    missing = [i for i in range(len(items)) if i not in recs]
    print(f"{len(recs)} records for {len(items)} {args.set} items; missing {len(missing)}", flush=True)

    jobs = []
    for qi, r in sorted(recs.items()):
        it = items[qi]
        assert r["db_id"] == it["db_id"] and r["gold_sql"] == it["query"], f"q{qi} does not match {args.set}"
        cands = {c["branch_id"]: c for c in r["candidates"]}
        preds = [r["maj_selected_sql"]] + [cands[b]["extracted_sql"] for b in BRANCHES] + [cands[b]["refined_sql"] for b in BRANCHES]
        jobs.append((qi, it["db_id"], it["query"], preds))

    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(args.procs, initializer=init, initargs=(args.db_dir, args.timeout)) as ex:
        for k, gold_ok, ex_list in ex.map(judge, jobs, chunksize=4):
            res[k] = (gold_ok, ex_list)
    print(f"executed in {time.time() - t0:.0f}s; gold failed on {sum(not g for g, _ in res.values())}", flush=True)

    nb = len(BRANCHES)
    by_level = defaultdict(list)
    rows = []
    for qi, (gold_ok, e) in res.items():
        lv = items[qi]["difficulty"]
        row = {"maj": e[0], "oracle": int(any(e[1 + nb:])), "oracle_pre": int(any(e[1:1 + nb]))}
        for j, b in enumerate(BRANCHES):
            row[f"{b}_pre"] = e[1 + j]
            row[b] = e[1 + nb + j]
        rows.append(row)
        by_level[lv].append(row)

    def pct(rs, k):
        return round(100.0 * sum(r[k] for r in rs) / max(1, len(rs)), 2)

    n = len(rows)
    metrics = {
        "set": args.set, "n": n, "n_expected": len(items), "missing": missing[:50],
        "maj_ex": pct(rows, "maj"), "oracle_ex": pct(rows, "oracle"), "oracle_pre_refine_ex": pct(rows, "oracle_pre"),
        "by_difficulty": {lv: {"n": len(by_level[lv]), "maj_ex": pct(by_level[lv], "maj"), "oracle_ex": pct(by_level[lv], "oracle")}
                          for lv in LEVELS if by_level[lv]},
        "branches": {b: {"ex_pre_refine": pct(rows, f"{b}_pre"), "ex": pct(rows, b)} for b in BRANCHES},
    }
    print(f"\n=== {args.set}: n={n}/{len(items)} | Maj@7 EX {metrics['maj_ex']} | Oracle@7 {metrics['oracle_ex']} "
          f"(before refine {metrics['oracle_pre_refine_ex']}) ===")
    for lv, m in metrics["by_difficulty"].items():
        print(f"  {lv:12s} n={m['n']:5d}  Maj@7 {m['maj_ex']:6.2f}  Oracle {m['oracle_ex']:6.2f}")
    print(f"  {'branch':14s} {'EX pre':>7s} {'EX post':>7s}")
    for b, m in metrics["branches"].items():
        print(f"  {b:14s} {m['ex_pre_refine']:7.2f} {m['ex']:7.2f}")
    out = Path(args.out) if args.out else Path(args.cands[0]).with_name(f"metrics_{Path(args.cands[0]).stem}.json")
    json.dump(metrics, open(out, "w", encoding="utf-8"), indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
