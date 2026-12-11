"""Merge a partial re-generation into a full run: Ket_Qua/kaggle/<base>/ with the answers of
Ket_Qua/kaggle/<base>_rerun<N>k/ substituted for the same ids -> Ket_Qua/kaggle/<out>/.
Usage (from VIR2/): ../.venv/bin/python code/merge_rerun.py --base cot --rerun cot_rerun4k --out cot_4k
"""
import argparse
import json

from common import OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--rerun", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    od = OUT / "kaggle" / a.out
    od.mkdir(parents=True, exist_ok=True)
    for s in ("dev", "test"):
        base = {r["i"]: r for r in map(json.loads, open(OUT / "kaggle" / a.base / f"responses_{s}.jsonl", encoding="utf-8"))}
        new = {r["i"]: r for r in map(json.loads, open(OUT / "kaggle" / a.rerun / f"responses_{s}.jsonl", encoding="utf-8"))}
        assert set(new) <= set(base)
        for i, r in new.items():
            base[i] = dict(r, rerun=a.rerun)
        with open(od / f"responses_{s}.jsonl", "w", encoding="utf-8") as f:
            for i in sorted(base):
                f.write(json.dumps(base[i], ensure_ascii=False) + "\n")
        cut = sum(r["finish_reason"] == "length" for r in new.values())
        print(f"{a.out} {s}: {len(base)} answers, {len(new)} replaced from {a.rerun}, still cut: {cut}, "
              f"errors: {sum(bool(r.get('error')) for r in new.values())}")


if __name__ == "__main__":
    main()
