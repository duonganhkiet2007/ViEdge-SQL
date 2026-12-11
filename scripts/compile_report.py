#!/usr/bin/env python3
"""Compile Markdown & JSON summary tables across all completed DAIL-SQL-Vi runs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repo root (was the team folder dail_sql_vi)
RES_DIR = ROOT / "results"

MODE_LABELS = {
    "M0_basic_0shot": "M0: Basic Text Schema (0-shot)",
    "M1_cr_0shot": "M1: DAIL Code Repr `CREATE TABLE` (0-shot)",
    "M2_cr_sl_0shot": "M2: + Vietnamese Schema Linking (0-shot)",
    "M3_cr_sl_vr_0shot": "M3: + Cross-lingual Value Retrieval (0-shot)",
    "M4_dail_qmask_5shot": "M4: + Masked Q-Sim 5-shot (DAIL Org, Phase 1)",
    "M5_dail_full_5shot": "M5: Full DAIL-SQL-Vi 5-shot (MQS + Pre-SQL >= 0.85)",
    "P1_mschema_0shot": "P1: New Preproc (BGE-M3 + BM25/LCS + Adaptive M-Schema, 0-shot)",
    "P2_mschema_dail_5shot": "P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1)",
}


def render_tag_table(tag_dir: Path) -> str:
    master = tag_dir / "master_summary.json"
    if not master.exists():
        return ""
    data = json.load(open(master, encoding="utf-8"))
    lines = [f"## Run: `{tag_dir.name}`\n"]
    for split in ["dev", "test"]:
        if split not in data:
            continue
        lines.append(f"### Split: `{split.upper()}`\n")
        lines.append(
            "| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mode_key, label in MODE_LABELS.items():
            if mode_key not in data[split]:
                continue
            entry = data[split][mode_key]
            s = entry["summary"]
            meta = entry["meta"]
            lines.append(
                f"| {label} | **{s['all']['EM']:.2f}%** | **{s['all']['EX']:.2f}%** | {s['all']['ValidSQL']:.2f}% | "
                f"{s['easy']['EM']:.1f} / {s['easy']['EX']:.1f} | "
                f"{s['medium']['EM']:.1f} / {s['medium']['EX']:.1f} | "
                f"{s['hard']['EM']:.1f} / {s['hard']['EX']:.1f} | "
                f"{s['extra']['EM']:.1f} / {s['extra']['EX']:.1f} | "
                f"{meta['elapsed_sec']}s |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    sections = ["# ViText2SQL — DAIL-SQL-Vi Benchmark Results\n"]
    for sub in sorted(RES_DIR.iterdir()):
        if sub.is_dir():
            sec = render_tag_table(sub)
            if sec:
                sections.append(sec)
    report = "\n".join(sections)
    out_md = ROOT / "BENCHMARK_RESULTS.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
