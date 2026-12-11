#!/usr/bin/env python3
"""
English Spider dev in the input format of the ViEdge-SQL pipeline (same layout as Phong's data/multispider_vi,
which gave Maj@7 82.11 on MultiSpider-VI dev with Qwen3.5-9B).

Writes data_spider/:
  dev.json     Spider dev (1034, original English questions; same order and SQL as MultiSpider-VI dev)
  train.json   few-shot pool = Spider train_spider + train_others (8659, original English questions): the English
               side of the MultiSpider-VI train pool the Vietnamese run used
  tables.json  Spider tables.json (166 DBs) plus the fields the pipeline reads: table_names_raw_vi /
               column_names_raw_vi = the English natural names (the Vietnamese run had MultiSpider's Vietnamese
               natural names there, with the same English original names), column_names_en = original names
Databases are not copied: the runner takes --db-dir (Spider database/, only the 20 dev DBs are opened).

Usage (from bird_viedge/): python3 scripts/prepare_spider.py
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/data/work/kietda/local/NCKH/data")
OUT = ROOT / "data_spider"
KEEP = ("db_id", "query", "question", "query_toks", "query_toks_no_value", "question_toks", "sql")


def main():
    OUT.mkdir(exist_ok=True)
    dev = json.load(open(DATA / "spider_data" / "dev.json", encoding="utf-8"))
    tables = json.load(open(DATA / "spider_data" / "tables.json", encoding="utf-8"))
    with zipfile.ZipFile(DATA / "spider_dl" / "spider_data.zip") as z:
        train = (json.loads(z.read("spider_data/train_spider.json"))
                 + json.loads(z.read("spider_data/train_others.json")))
    ms_dev = json.load(open(DATA / "multispider_vi" / "with_english_value" / "dev_vi.json", encoding="utf-8"))
    assert len(dev) == len(ms_dev) == 1034 and len(train) == 8659 and len(tables) == 166
    assert all(a["db_id"] == b["db_id"] and a["query"] == b["query"] for a, b in zip(dev, ms_dev))
    ids = {t["db_id"] for t in tables}
    assert all(x["db_id"] in ids for x in dev + train)
    for name, rows in (("dev", dev), ("train", train)):
        rows = [{k: x[k] for k in KEEP} for x in rows]
        json.dump(rows, open(OUT / f"{name}.json", "w", encoding="utf-8"), ensure_ascii=False)
    for d in tables:
        d["table_names_raw_vi"] = list(d["table_names"])
        d["column_names_raw_vi"] = [list(x) for x in d["column_names"]]
        d["column_names_en"] = [list(x) for x in d["column_names_original"]]
    json.dump(tables, open(OUT / "tables.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"dev {len(dev)} | train {len(train)} | tables {len(tables)} | dev DBs {len({x['db_id'] for x in dev})} -> {OUT}")
    print("example:", dev[0]["question"], "|", dev[0]["query"])


if __name__ == "__main__":
    main()
