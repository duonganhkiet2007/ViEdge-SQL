"""CHESS, Pha 3: CHESS's own final predictions -> one SQL per line, in gold order (for code/eval_ex.py).

CHESS writes <run folder>/-predictions.json {question_id: "<SQL>\\t----- bird -----\\t<db_id>" or 0 (no final SQL)};
the final SQL is CHESS's own choice (the SQL of the last generation/revision step, see workflow/agents/evaluation.py).
question_id = index in the split, so the order is the gold order. Missing / 0 -> empty line (scored as wrong).
Also prints per-run diagnostics from the per-question execution histories: tool errors and timings.

Usage (from VIR2/): ../.venv/bin/python code/chess/chess_to_sql.py --results Ket_Qua/kaggle/chess/results \\
                        --split dev [--stem vitext_dev] [--run chess]
Writes Ket_Qua/pred/<run>/pred_<split>.sql.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402

N = {"dev": 954, "test": 1908}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="the results/ folder downloaded from the kernel")
    ap.add_argument("--split", required=True, choices=list(N))
    ap.add_argument("--stem", default=None, help="data file stem, default vitext_<split>")
    ap.add_argument("--run", default="chess")
    a = ap.parse_args()
    stem = a.stem or f"vitext_{a.split}"
    runs = sorted(Path(a.results).glob(f"dev/*/{stem}/*/-predictions.json"))
    if not runs:
        sys.exit(f"no -predictions.json for {stem} under {a.results}")
    folder = runs[-1].parent
    raw = json.load(open(runs[-1], encoding="utf-8"))
    preds, diag = [""] * N[a.split], Counter()
    for qid, v in raw.items():
        if v:
            preds[int(qid)] = " ".join(v.split("\t----- bird -----\t")[0].split())
            diag["final_sql"] += 1
        else:
            diag["no_final_sql"] += 1
    tool_err, secs = Counter(), Counter()
    for f in folder.glob("*.json"):
        if not re.match(r"\d+_", f.name):
            continue
        diag["histories"] += 1
        for step in json.load(open(f, encoding="utf-8")):
            if isinstance(step, dict) and "tool_name" in step:
                if step.get("status") == "error":
                    tool_err[step["tool_name"]] += 1
                secs[step["tool_name"]] += step.get("execution_time", 0) or 0
    out = OUT / "pred" / a.run / f"pred_{a.split}.sql"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(preds) + "\n", encoding="utf-8")
    print(f"{a.run} {a.split}: {folder}\n  {dict(diag)}\n  tool errors: {dict(tool_err)}")
    n = max(diag["histories"], 1)
    print("  mean seconds per question by tool:", {k: round(v / n, 1) for k, v in secs.most_common()})
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
