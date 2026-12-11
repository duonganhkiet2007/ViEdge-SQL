"""MAC-SQL, Pha 3: run.py outputs (all shards) -> one SQL per line in gold order (for code/eval_ex.py).

The prediction is MAC-SQL's own `pred` (the Decomposer's SQL, or the Refiner's last fix), whitespace-collapsed as
run.py does (replace_multiple_spaces) and put on one line. Questions with no output line (run.py skipped them twice)
or whose pred is MAC-SQL's "error: ..." placeholder -> empty line (scored as wrong).

Usage (from VIR2/): ../.venv/bin/python code/macsql/macsql_to_sql.py --results Ket_Qua/kaggle/macsql/macsql_out \\
                        --split dev [--run macsql]
Writes Ket_Qua/pred/<run>/pred_<split>.sql; prints Selector / Refiner statistics.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402

N = {"dev": 954, "test": 1908}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder holding <split>/shard_*/")
    ap.add_argument("--split", required=True, choices=list(N))
    ap.add_argument("--run", default="macsql")
    a = ap.parse_args()
    shards = sorted(Path(a.results, a.split).glob("shard_*"))
    if not shards:
        sys.exit(f"no shards under {Path(a.results, a.split)}")
    preds, st = [None] * N[a.split], Counter()
    for sh in shards:
        ids = json.load(open(sh / "ids.json"))
        f = sh / "output_spider.json"
        for line in (open(f, encoding="utf-8") if f.exists() else []):
            if not line.strip():
                continue
            o = json.loads(line)
            g = ids[o["idx"]]
            if preds[g] is not None:
                st["duplicate"] += 1
            sql = " ".join(str(o.get("pred", "")).split())
            if sql.startswith("error:"):
                st["error_placeholder"] += 1
                sql = ""
            preds[g] = sql
            st["answered"] += 1
            st["pruned"] += bool(o.get("pruned"))
            st["refined"] += bool(o.get("fixed"))
            st[f"try_times={o.get('try_times')}"] += 1
    st["no_output"] = sum(p is None for p in preds)
    out = OUT / "pred" / a.run / f"pred_{a.split}.sql"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(p or "" for p in preds) + "\n", encoding="utf-8")
    print(f"{a.run} {a.split}: {len(shards)} shards, {dict(sorted(st.items()))}\n  -> {out}")


if __name__ == "__main__":
    main()
