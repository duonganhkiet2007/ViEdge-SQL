#!/usr/bin/env python3
"""
Fast 0-LLM Finalizer: Re-score any completed generator_v2_pot2_*.jsonl using the final locked
`weighted_majority_vote_v2` (OK > SOFT_EMPTY, -0.25 all-refined penalty, cleanest representative)
and export `preds_<split>_maj7.sql` + `summary_<split>_maj7.json` (plus per-branch files if missing).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT_PROJECT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
sys.path.insert(0, str(ROOT_PROJECT))

from src.evaluator import ViText2SQLEvaluator
from src.multi_generator import BRANCH_ORDER_V2, CandidateResult, weighted_majority_vote_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=str, required=True)
    ap.add_argument("--data-dir", type=str, default=str(ROOT_PROJECT / "data" / "processed"))
    ap.add_argument("--split", type=str, default="dev")
    ap.add_argument("--out-tag", type=str, default="qwen3_5_9b_multi_gen_v2_pot2")
    args = ap.parse_args()

    pdir = Path(args.data_dir)
    out_dir = ROOT_PROJECT / "results" / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    items = json.load(open(pdir / f"{args.split}.json", encoding="utf-8"))
    records = sorted(
        [json.loads(l) for l in open(args.jsonl, encoding="utf-8") if l.strip()],
        key=lambda r: int(r["question_id"]),
    )
    assert len(records) == len(items), f"Expected {len(items)} records, got {len(records)}"

    ev = ViText2SQLEvaluator(processed_dir=pdir)
    maj_preds = []
    for r in records:
        cands = [CandidateResult(**c) for c in r["candidates"]]
        maj_preds.append(weighted_majority_vote_v2(cands))

    ev_maj = ev.evaluate_predictions(items, maj_preds)
    with open(out_dir / f"preds_{args.split}_maj7.sql", "w", encoding="utf-8") as f:
        for ps, it in zip(maj_preds, items):
            f.write(f"{ps}\t{it['db_id']}\n")
    json.dump(
        {
            "meta": {"out_tag": args.out_tag, "split": args.split, "branch": "maj7_final", "num_items": len(items)},
            "summary": ev_maj["summary"],
        },
        open(out_dir / f"summary_{args.split}_maj7.json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )

    s = ev_maj["summary"]["all"]
    print(f"FINAL Weighted Maj@7 ({args.split.upper()}, n={len(items)}): EX={s['EX']:.2f}% ({s['ex_count']}/{len(items)}) | EM={s['EM']:.2f}% | Valid={s['ValidSQL']:.2f}%")
    for lv in ("easy", "medium", "hard", "extra"):
        if lv in ev_maj["summary"]:
            sl = ev_maj["summary"][lv]
            print(f"  {lv:6s} (n={sl['count']:3d}): EX={sl['EX']:6.2f}% | EM={sl['EM']:6.2f}%")


if __name__ == "__main__":
    main()
