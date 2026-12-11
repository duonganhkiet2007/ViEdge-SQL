#!/usr/bin/env python3
"""
Score ViEdge-SQL Maj@7 on Spider dev, English (this repo's Kaggle run) and Vietnamese (Phong's MultiSpider-VI run,
outputs/generator_v2_pot2_multispider_dev_candidates.jsonl, Maj@7 82.11 by his scorer), with the same scorer as the
OmniSQL / Qwen2.5-Coder MultiSpider rows: baselines/eval_ex_multispider.py (test-suite result_eq, gold = Spider dev
query on Spider's English DB, DISTINCT removed, 30 s). A question missing from the candidates counts as wrong (empty SQL).

Writes results/preds_spider_{en,vi}_maj7.jsonl and Ket_Qua/eval/viedge_ms_{en,viq}_maj7_qwen35_msdev/,
then rebuilds Ket_Qua/BANG_MULTISPIDER.md (multispider_table.py).

Usage (from bird_viedge/): ../.venv/bin/python scripts/score_spider.py --en kaggle/kernels/spider-dev/output/outputs/cands_spider_dev_*.jsonl
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIR2 = ROOT                                   # repo root; baseline scorers in baselines/
PY = Path(sys.executable)
VI_CANDS = ROOT / "outputs" / "generator_v2_pot2_multispider_dev_candidates.jsonl"  # from scripts/run_multi_generator_v2.py
N = 1034


def to_preds(files, out):
    recs = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if 0 <= int(r["question_id"]) < N:
                    recs[int(r["question_id"])] = r
    with open(out, "w", encoding="utf-8") as fo:
        for i in range(N):
            fo.write(json.dumps({"i": i, "sql": recs[i]["maj_selected_sql"] if i in recs else ""}, ensure_ascii=False) + "\n")
    return len(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en", nargs="+", required=True)
    ap.add_argument("--vi", nargs="+", default=[str(VI_CANDS)])
    a = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    for lang, files, run in (("en", a.en, "viedge_ms_en_maj7"), ("vi", a.vi, "viedge_ms_viq_maj7")):
        pred = ROOT / "results" / f"preds_spider_{lang}_maj7.jsonl"
        n = to_preds(files, pred)
        print(f"[{lang}] {n}/{N} questions have candidates -> {pred}", flush=True)
        out = VIR2 / "Ket_Qua" / "eval" / f"{run}_qwen35_msdev"
        r = subprocess.run([str(PY), str(VIR2 / "baselines" / "eval_ex_multispider.py"), "--pred", str(pred), "--out", str(out)],
                           capture_output=True, text=True, cwd=VIR2)
        if r.returncode:
            raise SystemExit(r.stderr[-3000:])
        s = json.load(open(out / "summary.json"))
        print(f"[{lang}] EX {s['EX']} ValidSQL {s['ValidSQL']} by value group "
              f"{ {k: v['EX'] for k, v in s['EX_by_value_group'].items()} }", flush=True)
    subprocess.run([str(PY), str(VIR2 / "baselines" / "multispider_table.py")], cwd=VIR2, check=True)


if __name__ == "__main__":
    main()
