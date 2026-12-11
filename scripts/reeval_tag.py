#!/usr/bin/env python3
"""Re-evaluate saved preds_<split>_<mode>.sql locally (where nltk_data exists) and update summaries + report."""
import argparse
import json
import sys
from pathlib import Path

ROOT_PROJECT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
sys.path.insert(0, str(ROOT_PROJECT))

from src.evaluator import ViText2SQLEvaluator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--modes", default="M5_dail_full_5shot")
    args = ap.parse_args()

    pdir = ROOT_PROJECT / "data" / "processed"
    rdir = ROOT_PROJECT / "results" / args.out_tag
    ev = ViText2SQLEvaluator(pdir)

    master_path = rdir / "master_summary.json"
    master = json.load(open(master_path, encoding="utf-8")) if master_path.exists() else {}

    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        items = json.load(open(pdir / f"{sp}.json", encoding="utf-8"))
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            pfile = rdir / f"preds_{sp}_{mode}.sql"
            if not pfile.exists():
                print(f"[SKIP] Missing {pfile}")
                continue
            preds = [l.rstrip("\n").split("\t")[0] for l in open(pfile, encoding="utf-8")]
            res = ev.evaluate_predictions(items, preds)

            sum_path = rdir / f"summary_{sp}_{mode}.json"
            old_meta = json.load(open(sum_path, encoding="utf-8")).get("meta", {}) if sum_path.exists() else {}
            with open(sum_path, "w", encoding="utf-8") as f:
                json.dump({"meta": old_meta, "summary": res["summary"]}, f, ensure_ascii=False, indent=2)
            with open(rdir / f"details_{sp}_{mode}.json", "w", encoding="utf-8") as f:
                json.dump(res["details"], f, ensure_ascii=False, indent=2)

            master.setdefault(sp, {})[mode] = {"meta": old_meta, "summary": res["summary"]}
            s_all = res["summary"]["all"]
            print(f"[REEVAL {args.out_tag} | {sp} | {mode}] EM={s_all['EM']:.2f}% ({s_all['em_count']}/{s_all['count']}) | EX={s_all['EX']:.2f}% ({s_all['ex_count']}/{s_all['count']}) | ValidSQL={s_all['ValidSQL']:.2f}%")

    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
