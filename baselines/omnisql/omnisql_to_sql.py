"""OmniSQL, Pha 3: raw responses -> one SQL per line, in gold order.

Greedy runs: the SQL is OmniSQL's own parse_response (train_and_evaluate/infer.py, copied verbatim below: the
LAST ```sql block, "" if none), whitespace flattened to one line for eval_ex.py.

Usage (from VIR2/): ../.venv/bin/python code/omnisql/omnisql_to_sql.py --run omnisql_greedy --split dev
Reads Ket_Qua/kaggle/<run>/responses_<split>.jsonl, writes Ket_Qua/pred/<run>/pred_<split>.sql.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402

N = {"dev": 954, "test": 1908, "msdev": 1034}   # msdev = MultiSpider-VI dev


def parse_response(response):  # verbatim from OmniSQL train_and_evaluate/infer.py
    pattern = r"```sql\s*(.*?)\s*```"

    sql_blocks = re.findall(pattern, response, re.DOTALL)

    if sql_blocks:
        # Extract the last SQL query in the response text and remove extra whitespace characters
        last_sql = sql_blocks[-1].strip()
        return last_sql
    else:
        # print("No SQL blocks found.")
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=list(N))
    a = ap.parse_args()
    if not a.run.endswith("_greedy"):
        sys.exit("only greedy runs are handled here (maj@8 needs execution-based voting)")
    resp = {}
    for line in (OUT / "kaggle" / a.run / f"responses_{a.split}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            resp[r["i"]] = r
    missing = [i for i in range(N[a.split]) if i not in resp]
    if missing:
        sys.exit(f"{len(missing)} responses missing, first {missing[:10]}")
    diag, preds = Counter(), []
    for i in range(N[a.split]):
        r = resp[i]
        text = (r["responses"] or [""])[0]
        diag["error"] += bool(r["error"])
        diag["cut_by_length"] += (r["finish_reasons"] or [None])[0] == "length"
        sql = parse_response(text)
        diag["no_sql_block"] += sql == ""
        diag["several_sql_blocks"] += len(re.findall(r"```sql", text)) > 1
        preds.append(" ".join(sql.split()))
    out = OUT / "pred" / a.run / f"pred_{a.split}.sql"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(preds) + "\n", encoding="utf-8")
    print(f"{a.run} {a.split}: {len(preds)} SQL -> {out}  {dict(diag)}")


if __name__ == "__main__":
    main()
