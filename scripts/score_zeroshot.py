#!/usr/bin/env python3
"""
Score "Qwen3.5-9B, zero-shot, our prompt" (kaggle/kernels_lvnnhn/zeroshot/output/resp_{spider,bird}.jsonl) with the
same scorers as the ViEdge-SQL rows of the table:
  spider  baselines/eval_ex_multispider.py (test-suite result_eq, Spider dev gold on Spider DBs) -> ViEdge 87.81
  bird    scripts/eval_bird.py judge (official BIRD rule: set of rows equal, 30 s) -> ViEdge 66.62
SQL = the team's extract_sql_from_response (last ```sql``` block, else the raw text); nothing else is changed.

Usage (from bird_viedge/): ../.venv/bin/python scripts/score_zeroshot.py
"""
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_bird  # noqa: E402
from src.postprocess import extract_sql_from_response  # noqa: E402

OUTD = ROOT / "kaggle" / "zeroshot_kernel" / "output"
VIR2 = ROOT                                   # repo root; baseline scorers in baselines/
PY = Path(sys.executable)
BIRD_DB = ROOT.parent / "data" / "BIRD_dev" / "dev_20240627" / "dev_databases"


def load(name, n):
    rows = {r["i"]: r for r in map(json.loads, open(OUTD / f"resp_{name}.jsonl", encoding="utf-8"))}
    assert len(rows) == n, (name, len(rows))
    info = dict(errors=sum(bool(r["error"]) for r in rows.values()),
                cut_by_length=sum(r["finish_reason"] == "length" for r in rows.values()))
    return [extract_sql_from_response(rows[i]["response"] or "") for i in range(n)], info


def main():
    res = {}
    # Spider
    preds, info = load("spider", 1034)
    pf = ROOT / "results" / "preds_spider_en_zeroshot.jsonl"
    with open(pf, "w", encoding="utf-8") as f:
        for i, s in enumerate(preds):
            f.write(json.dumps({"i": i, "sql": s}, ensure_ascii=False) + "\n")
    out = VIR2 / "Ket_Qua" / "eval" / "zeroshot_ms_en_qwen35_msdev"
    subprocess.run([str(PY), str(VIR2 / "baselines" / "eval_ex_multispider.py"), "--pred", str(pf), "--out", str(out)],
                   cwd=VIR2, check=True, capture_output=True)
    s = json.load(open(out / "summary.json"))
    res["spider"] = dict(EX=s["EX"], ValidSQL=s["ValidSQL"], by_hardness={k: v["EX"] for k, v in s["EX_by_hardness"].items()}, **info)
    # BIRD
    items = json.load(open(ROOT / "data" / "dev_en.json", encoding="utf-8"))
    preds, info = load("bird", len(items))
    jobs = [(i, it["db_id"], it["query"], [p]) for i, (it, p) in enumerate(zip(items, preds))]
    with ProcessPoolExecutor(8, initializer=eval_bird.init, initargs=(BIRD_DB, 30.0)) as ex:
        got = {k: (ok, v[0]) for k, ok, v in ex.map(eval_bird.judge, jobs, chunksize=4)}
    by = defaultdict(list)
    for i, it in enumerate(items):
        by[it["difficulty"]].append(got[i][1])
        by["all"].append(got[i][1])
    pct = lambda v: round(100 * sum(v) / len(v), 2)  # noqa: E731
    res["bird"] = dict(EX=pct(by["all"]), n=len(items), gold_fail=sum(not g[0] for g in got.values()),
                       by_difficulty={k: dict(n=len(by[k]), EX=pct(by[k])) for k in eval_bird.LEVELS}, **info)
    with open(ROOT / "results" / "preds_bird_dev_zeroshot.jsonl", "w", encoding="utf-8") as f:
        for i, p in enumerate(preds):
            f.write(json.dumps({"i": i, "question_id": items[i]["question_id"], "sql": p, "ex": got[i][1]}, ensure_ascii=False) + "\n")
    json.dump(res, open(ROOT / "results" / "metrics_zeroshot.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
