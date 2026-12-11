#!/usr/bin/env python3
"""
Row "Qwen3.5-9B, zero-shot, our prompt": Qwen3.5-9B alone, ONE call per question, none of the ViEdge-SQL stages
(no schema linking / column pruning, no value grounding, no regex hints, no few-shot, no Self-Refine, no voting).
"Our prompt" = the prompt text the team wrote for ViEdge-SQL, kept as is:
  system  STRICT_VLLM_SYSTEM_PROMPT (src/llm_clients.py)
  user    the team's M-Schema header + the FULL M-Schema of the database (every table and column, type, primary key,
          description, 3 sample values, foreign keys; same layout as format_adaptive_mschema, but nothing pruned and
          no retrieved values), [Evidence] block for BIRD (same text as the BIRD runner), "### Question", and the
          team's output line "Output the final SQLite query inside a single ```sql ... ``` block."
Decoding (on Kaggle): greedy, temperature 0, thinking off, one sample.

Sets: spider = English Spider dev (data_spider, 1034); bird = BIRD dev (data/dev_en.json, 1534, with evidence;
identifiers with spaces etc. in backticks and BIRD column descriptions, as in the BIRD ViEdge run).
Writes zeroshot/prompts_<set>.jsonl: {"i", "db_id", "system", "user"}.

Usage (from bird_viedge/): ../.venv/bin/python scripts/build_zeroshot_prompts.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.llm_clients import STRICT_VLLM_SYSTEM_PROMPT  # noqa: E402
from src.mschema_preproc import MSchemaPreprocessor  # noqa: E402

NCKH = ROOT.parent
HEADER = "/* Dưới đây là cấu trúc CSDL SQLite ở định dạng M-Schema (sử dụng chính xác tên bảng và tên cột đã khai báo): */\n"
OUTPUT_LINE = "Output the final SQLite query inside a single ```sql ... ``` block."
EVIDENCE_HDR = "[Evidence]\n/* External knowledge for this question: follow these definitions, formulas and value mappings exactly. */\n"
SETS = {
    "spider": dict(items=ROOT / "data_spider" / "dev.json", tables=ROOT / "data_spider" / "tables.json",
                   db_dir=NCKH / "data" / "spider_data" / "database", col_desc=None, quote=False),
    "bird": dict(items=ROOT / "data" / "dev_en.json", tables=ROOT / "data" / "tables_en.json",
                 db_dir=NCKH / "data" / "BIRD_dev" / "dev_20240627" / "dev_databases",
                 col_desc=ROOT / "data" / "col_desc.json", quote=True),
}


def metadata(cfg, items, idx_dir):
    """the team's offline M-Schema metadata (types, PK, FK, descriptions, 3 samples) without building any index"""
    p = MSchemaPreprocessor.__new__(MSchemaPreprocessor)
    p.tables_by_id = {t["db_id"]: t for t in json.load(open(cfg["tables"], encoding="utf-8"))}
    p.index_db_ids = {x["db_id"] for x in items}
    p.db_dir = Path(cfg["db_dir"])
    p.idx_dir = Path(idx_dir)
    p.idx_dir.mkdir(parents=True, exist_ok=True)
    p.quote_identifiers = cfg["quote"]
    p.col_desc_map = {}
    if cfg["col_desc"]:
        raw = json.load(open(cfg["col_desc"], encoding="utf-8"))
        p.col_desc_map = {db: {(t.lower(), c.lower()): d for t, c, d in rows} for db, rows in raw.items()}
    p.meta_by_db = p._load_or_build_metadata()
    return p


def full_mschema(p, db_id):
    meta, db, qi = p.meta_by_db[db_id], p.tables_by_id[db_id], p.qident
    lines = [f"【DB_ID】 {db_id}", "【Schema】"]
    for t in meta["tables"]:
        lines.append(f"# Table: {qi(t['name'])}")
        col_strs = []
        for c in t["columns"]:
            parts = [f"{qi(c['name'])}:{c['type']}"]
            if c["is_pk"]:
                parts.append("Primary Key")
            if c["desc"] and c["desc"] != c["name"]:
                parts.append(c["desc"])
            if c["samples"]:
                parts.append("Examples: [" + ", ".join(f'"{v}"' for v in c["samples"][:3]) + "]")
            col_strs.append("  (" + ", ".join(parts) + ")")
        lines.append("[\n" + ",\n".join(col_strs) + "\n]")
    tabs, cols = db["table_names_original"], db["column_names_original"]
    fks = [f"{qi(tabs[st])}.{qi(cols[sc][1])} = {qi(tabs[tt])}.{qi(cols[tc][1])}" for st, sc, tt, tc in meta["foreign_keys"]]
    if fks:
        lines += ["【Foreign keys】", *fks]
    return "\n".join(lines)


def main():
    out = ROOT / "zeroshot"
    out.mkdir(exist_ok=True)
    for name, cfg in SETS.items():
        items = json.load(open(cfg["items"], encoding="utf-8"))
        p = metadata(cfg, items, out / f"meta_{name}")
        schema = {db: full_mschema(p, db) for db in p.meta_by_db}
        rows = []
        for i, it in enumerate(items):
            blocks = [HEADER + schema[it["db_id"]]]
            ev = (it.get("evidence") or "").strip()
            if ev:
                blocks.append(EVIDENCE_HDR + ev)
            blocks.append(f"### Question\n{it['question'].strip()}")
            blocks.append(OUTPUT_LINE)
            rows.append({"i": i, "db_id": it["db_id"], "system": STRICT_VLLM_SYSTEM_PROMPT, "user": "\n\n".join(blocks)})
        with open(out / f"prompts_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        L = sorted(len(r["system"]) + len(r["user"]) for r in rows)
        print(f"{name}: {len(rows)} prompts, chars median {L[len(L) // 2]}, max {L[-1]} -> {out / f'prompts_{name}.jsonl'}")
    (out / "example_spider.txt").write_text(rows and json.loads(open(out / "prompts_spider.jsonl").readline())["user"],
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
