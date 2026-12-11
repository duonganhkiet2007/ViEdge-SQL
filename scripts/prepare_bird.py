#!/usr/bin/env python3
"""
Convert BIRD dev + the MultiSpider/Spider few-shot pool into the input format of the ViEdge-SQL pipeline.

Writes into --out (default /data/work/kietda/local/NCKH/bird_viedge/data):
  tables.json        BIRD dev tables (11 DBs) + few-shot pool tables (166 Spider DBs, db_id prefixed "spider__"),
                     with the extra fields the pipeline expects (table_names_raw_vi, column_names_raw_vi,
                     column_names_en) and composite primary keys flattened.
                     Two pool table variants: tables_en.json (English natural names, used to mask English
                     pool questions) and tables_vi.json (MultiSpider Vietnamese names, for Vietnamese questions).
  col_desc.json      {db_id: [[table, column, description], ...]} from BIRD database_description/*.csv
  dev_en.json        1534 BIRD dev questions (question, evidence, query, db_id, difficulty, question_id)
  vi300.json         300 Vietnamese BIRD questions (ViPERSQL subset) with evidence + question_id of the source item
  en300.json         the same 300 questions in English (to compare EN vs VI on the same items)
  pool_en.json       8659 MultiSpider train items, English question (from question_toks)
  pool_vi.json       8659 MultiSpider train items, Vietnamese question

BIRD db_ids collide with Spider db_ids (e.g. formula_1), hence the "spider__" prefix on the pool.
"""
import argparse
import csv
import json
import re
from pathlib import Path

BIRD_DIR = Path("/data/work/kietda/local/NCKH/data/BIRD_dev/dev_20240627")
VIPER_DIR = Path("/data/work/kietda/local/NCKH/data/ViPERSQL/dataset/BIRD")
PHONG_DATA = Path(__file__).resolve().parents[1] / "data"  # MultiSpider-VI tables (data/multispider_vi)
POOL_PREFIX = "spider__"

COARSE = {"text": "text", "integer": "number", "real": "number", "date": "time", "datetime": "time"}


def flat_pks(pks):
    out = []
    for p in pks:
        out.extend(p if isinstance(p, list) else [p])
    return sorted(set(out))


def convert_bird_table(d):
    d = dict(d)
    d["primary_keys"] = flat_pks(d["primary_keys"])
    d["column_types"] = [COARSE.get(t.lower(), "others") for t in d["column_types"]]
    d["table_names_raw_vi"] = list(d["table_names"])
    d["column_names_raw_vi"] = [list(x) for x in d["column_names"]]
    d["column_names_en"] = [list(x) for x in d["column_names_original"]]
    return d


def read_csv_any(path):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    return []


def clean(s):
    return re.sub(r"\s+", " ", (s or "").replace("﻿", "")).strip()


def bird_col_desc(db_dir, table):
    """[[table, column, description]] for one BIRD DB, matching CSV files to tables case-insensitively."""
    out = []
    desc_dir = db_dir / "database_description"
    files = {p.stem.lower(): p for p in desc_dir.glob("*.csv")}
    for t in table["table_names_original"]:
        p = files.get(t.lower())
        if p is None:
            print(f"  [warn] no description csv for {db_dir.name}.{t}")
            continue
        for row in read_csv_any(p):
            row = {clean(k).lower(): v for k, v in row.items() if k}
            col = clean(row.get("original_column_name"))
            if not col:
                continue
            full = clean(row.get("column_name"))
            desc = clean(row.get("column_description"))
            val = clean(row.get("value_description"))
            parts = []
            if full and full.lower() != col.lower():
                parts.append(full)
            if desc and desc.lower() not in (col.lower(), full.lower()):
                parts.append(desc)
            text = "; ".join(parts) if parts else (desc or full)
            if val:
                text = (text + " | values: " if text else "values: ") + (val[:200] + ("..." if len(val) > 200 else ""))
            if text:
                out.append([t, col, text])
    return out


def unquote_toks(toks):
    s = " ".join(toks)
    s = s.replace("``", '"').replace("''", '"')
    s = re.sub(r"\s+([?.,!;:)])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/work/kietda/local/NCKH/bird_viedge/data")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- BIRD tables + descriptions
    bird_tables = [convert_bird_table(d) for d in json.load(open(BIRD_DIR / "dev_tables.json", encoding="utf-8"))]
    col_desc = {}
    for t in bird_tables:
        col_desc[t["db_id"]] = bird_col_desc(BIRD_DIR / "dev_databases" / t["db_id"], t)
    n_desc = sum(len(v) for v in col_desc.values())
    n_cols = sum(len(t["column_names"]) - 1 for t in bird_tables)
    print(f"BIRD: {len(bird_tables)} DBs, {n_cols} columns, {n_desc} description rows")

    # ---- pool tables (Spider DBs; .sqlite files are not needed, only names for masking)
    spider = {d["db_id"]: d for d in json.load(open(PHONG_DATA / "spider_raw/data/tables.json", encoding="utf-8"))}
    ms_vi = {d["db_id"]: d for d in json.load(open(PHONG_DATA / "multispider_vi/tables.json", encoding="utf-8"))}
    pool_tabs = {"en": [], "vi": []}
    for db_id, d in spider.items():
        e = dict(d)
        e["db_id"] = POOL_PREFIX + db_id
        e["table_names_raw_vi"] = list(d["table_names"])
        e["column_names_raw_vi"] = [list(x) for x in d["column_names"]]
        e["column_names_en"] = [list(x) for x in d["column_names_original"]]
        pool_tabs["en"].append(e)
        v = dict(ms_vi.get(db_id, e))
        v["db_id"] = POOL_PREFIX + db_id
        if "table_names_raw_vi" not in v:
            v["table_names_raw_vi"] = list(v["table_names"])
            v["column_names_raw_vi"] = [list(x) for x in v["column_names"]]
            v["column_names_en"] = [list(x) for x in v["column_names_original"]]
        pool_tabs["vi"].append(v)
    for lang in ("en", "vi"):
        json.dump(bird_tables + pool_tabs[lang], open(out / f"tables_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(col_desc, open(out / "col_desc.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- BIRD dev questions
    dev = json.load(open(BIRD_DIR / "dev.json", encoding="utf-8"))
    dev_en = [
        {"question_id": x["question_id"], "db_id": x["db_id"], "question": x["question"], "evidence": x["evidence"],
         "query": x["SQL"], "difficulty": x["difficulty"]}
        for x in dev
    ]
    json.dump(dev_en, open(out / "dev_en.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- VI300 (ViPERSQL): EN and VI files are aligned line by line; the EN question identifies the dev item
    vi = json.load(open(VIPER_DIR / "vi/test.json", encoding="utf-8"))
    en = json.load(open(VIPER_DIR / "en/test.json", encoding="utf-8"))
    by_q = {}
    for x in dev_en:
        by_q.setdefault((x["db_id"], x["question"].strip()), x)
    vi300, en300 = [], []
    for a, b in zip(vi, en):
        assert a["db_id"] == b["db_id"] and a["SQL"] == b["SQL"]
        src = by_q[(b["db_id"], b["question"].strip())]
        assert src["query"] == b["SQL"]
        vi300.append(dict(src, question=a["question"]))
        en300.append(dict(src))
    json.dump(vi300, open(out / "vi300.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(en300, open(out / "en300.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- few-shot pool: MultiSpider train (8659) in both languages
    train = json.load(open(PHONG_DATA / "multispider_vi/train.json", encoding="utf-8"))
    pool_en, pool_vi = [], []
    for x in train:
        toks = x["question_toks"]
        if isinstance(toks, str):
            import ast
            toks = ast.literal_eval(toks)
        base = {"db_id": POOL_PREFIX + x["db_id"], "query": x["query"]}
        pool_en.append(dict(base, question=unquote_toks(toks)))
        pool_vi.append(dict(base, question=x["question"]))
    json.dump(pool_en, open(out / "pool_en.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(pool_vi, open(out / "pool_vi.json", "w", encoding="utf-8"), ensure_ascii=False)

    print(f"dev_en {len(dev_en)} | vi300 {len(vi300)} | en300 {len(en300)} | pool {len(pool_en)}")
    print("example pool EN:", pool_en[0]["question"], "| VI:", pool_vi[0]["question"])
    print("example vi300:", vi300[0]["question"], "| evidence:", vi300[0]["evidence"])
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
