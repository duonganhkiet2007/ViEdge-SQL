#!/usr/bin/env python3
"""Per-branch / refine / vote analysis of ViEdge-SQL candidate JSONLs on BIRD (re-executes every SQL)."""
import json, sqlite3, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DB = Path("/data/work/kietda/local/NCKH/data/BIRD_dev/dev_20240627/dev_databases")
BR = ["dc_greedy", "dc_sample_1", "dc_sample_2", "qp_greedy", "qp_sample_1", "pot_sample", "pot_sample_2"]


def run(sql, db):
    c = sqlite3.connect(f"file:{DB/db/(db+'.sqlite')}?mode=ro", uri=True)
    c.text_factory = lambda b: b.decode("utf-8", "replace")
    t0 = time.time(); c.set_progress_handler(lambda: 1 if time.time() - t0 > 30 else 0, 10000)
    try:
        return "ok", frozenset(c.execute(sql).fetchall())
    except Exception as e:
        return ("timeout" if "interrupt" in str(e).lower() else "error"), None
    finally:
        c.close()


def job(r):
    st_g, g = run(r["gold_sql"], r["db_id"])
    out = {"maj": None, "b": {}}
    cache = {}
    def judge(sql):
        if sql not in cache:
            st, res = run(sql, r["db_id"])
            if st == "ok" and not res: st = "empty"
            cache[sql] = (st, int(g is not None and res is not None and res == g))
        return cache[sql]
    out["maj"] = judge(r["maj_selected_sql"])[1]
    for c in r["candidates"]:
        out["b"][c["branch_id"]] = (judge(c["extracted_sql"]), judge(c["refined_sql"]), c["was_refined"],
                                    c["completion_tokens"], c["exec_result_hash"])
    return out


def main(files, label):
    recs = [json.loads(l) for f in files for l in open(f) if l.strip()]
    with ProcessPoolExecutor(16) as ex:
        res = list(ex.map(job, recs, chunksize=4))
    n = len(res)
    print(f"\n######## {label}  n={n}")
    print(f"{'branch':13s} {'EXpre':>6s} {'EXpost':>6s} | {'HARD':>4s} {'TO':>3s} {'EMPTY':>5s} | {'refined':>7s} {'fix':>4s} {'break':>5s} | {'tok':>5s} {'uniq':>4s}")
    for b in BR:
        pre = [x["b"][b][0] for x in res]; post = [x["b"][b][1] for x in res]
        st = Counter(p[0] for p in pre)
        refined = sum(x["b"][b][2] for x in res)
        fix = sum(1 for x in res if x["b"][b][0][1] == 0 and x["b"][b][1][1] == 1)
        brk = sum(1 for x in res if x["b"][b][0][1] == 1 and x["b"][b][1][1] == 0)
        tok = sum(x["b"][b][3] for x in res) / n
        uniq = sum(1 for x in res if x["b"][b][1][1] and sum(x["b"][o][1][1] for o in BR) == 1)
        print(f"{b:13s} {100*sum(p[1] for p in pre)/n:6.2f} {100*sum(p[1] for p in post)/n:6.2f} | "
              f"{st['error']:4d} {st['timeout']:3d} {st['empty']:5d} | {refined:7d} {fix:4d} {brk:5d} | {tok:5.0f} {uniq:4d}")
    maj = sum(x["maj"] for x in res); orc = sum(any(x["b"][b][1][1] for b in BR) for x in res)
    print(f"Maj@7 {100*maj/n:.2f} | Oracle {100*orc/n:.2f} | oracle-right-but-vote-wrong {orc-maj} ({100*(orc-maj)/n:.1f}%)")
    # vote agreement: size of the largest execution cluster (OK results only)
    agree = defaultdict(lambda: [0, 0])
    for x in res:
        hs = Counter(x["b"][b][4] for b in BR if not x["b"][b][4].startswith(("ERR", "EMPTY")))
        k = max(hs.values()) if hs else 0
        agree[k][0] += 1; agree[k][1] += x["maj"]
    print("largest cluster size -> #questions, Maj EX:",
          ", ".join(f"{k}/7: {v[0]} ({100*v[1]/v[0]:.0f}%)" for k, v in sorted(agree.items(), reverse=True)))
    nright = Counter(sum(x["b"][b][1][1] for b in BR) for x in res)
    print("#branches correct -> #questions:", dict(sorted(nright.items())))


if __name__ == "__main__":
    K = "/data/work/kietda/local/NCKH/bird_viedge/kaggle/kernels"
    main([f"{K}/dev-s{s}/output/outputs/cands_dev_en_s{s}of3.jsonl" for s in range(3)], "BIRD dev EN (1534)")
    main([f"{K}/vi300/output/outputs/cands_vi300_s0of1.jsonl"], "BIRD vi300")
