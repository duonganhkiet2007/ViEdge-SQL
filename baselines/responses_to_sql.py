"""Pha 3: raw LLM responses -> one SQL per line, in gold order.

Primary prediction = what ViPERSQL itself would keep, whitespace flattened to one line:
  zero-shot / few-shot runs: BaseStrategy.clean_sql_response(response);
  cot, cot_*:                CoTStrategy._extract_reasoning_and_sql(response), then clean_sql_response. A second, more forgiving extraction (strip <think>, take the first ```sql block or the text from
the first SELECT/WITH, cut at the first ';') is written separately for the appendix only.

Usage (from VIR2/): ../.venv/bin/python code/responses_to_sql.py --run dicl --split dev
Reads Ket_Qua/kaggle/<run>/responses_<split>.jsonl, writes Ket_Qua/pred/<run>/pred_<split>.sql, pred_<split>_robust.sql and prints format diagnostics.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from common import OUT, VIPER  # noqa: E402

sys.path.insert(0, str(VIPER))
from mint.strategies.base import BaseStrategy  # noqa: E402
from mint.strategies.cot import CoTStrategy  # noqa: E402

N = {"dev": 954, "test": 1908}


def one_line(s):
    return " ".join((s or "").split())


def robust(resp):
    t = re.sub(r"<think>.*?</think>", " ", resp or "", flags=re.S)
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", t, flags=re.S | re.I)
    if m:
        t = m.group(1)
    else:
        m = re.search(r"\b(select|with)\b", t, flags=re.I)
        t = t[m.start():] if m else t
    return t.split(";")[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(N))
    ap.add_argument("--run", required=True, help="vir2, dicl, zeroshot, cot, random_s1, ...")
    a = ap.parse_args()
    responses = OUT / "kaggle" / a.run / f"responses_{a.split}.jsonl"

    resp = {}
    for line in responses.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            resp[r["i"]] = r
    missing = [i for i in range(N[a.split]) if i not in resp]
    if missing:
        sys.exit(f"{len(missing)} responses missing, first {missing[:10]}")

    prim, rob, diag = [], [], Counter()
    for i in range(N[a.split]):
        r = resp[i]
        text = r.get("response") or ""
        if a.run.startswith("cot"):
            text = CoTStrategy._extract_reasoning_and_sql(None, text)[1]
        p = one_line(BaseStrategy.clean_sql_response(None, text))
        prim.append(p)
        rob.append(one_line(robust(r.get("response") or "")))
        low = p.lower()
        diag["empty"] += not p
        diag["contains_<think>"] += "<think>" in (r.get("response") or "")
        diag["not_starting_with_select_or_with"] += bool(p) and not re.match(r"\(?\s*(select|with)\b", low)
        diag["contains_';'_inside"] += ";" in p
        diag["contains_```"] += "```" in p
        diag["finish_reason=length"] += r.get("finish_reason") == "length"
        diag["request_error"] += bool(r.get("error"))
        diag["primary != robust"] += p != rob[-1]
    out = OUT / "pred" / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / f"pred_{a.split}.sql").write_text("\n".join(prim) + "\n", encoding="utf-8")
    (out / f"pred_{a.split}_robust.sql").write_text("\n".join(rob) + "\n", encoding="utf-8")
    print(f"{a.run} {a.split}: {N[a.split]} predictions written to {out}")
    for k, v in diag.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
