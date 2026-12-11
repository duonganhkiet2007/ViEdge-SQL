"""Shared paths and loaders for the ViR2 / ViText2SQL EX evaluation."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]              # NCKH/ (data/ and .venv/ live here)
VIR2 = Path(__file__).resolve().parents[1]              # NCKH/VIR2/ (code/ + Ket_Qua/)
DATA = ROOT / "data"
SPIDER = DATA / "spider_data"
VIT = DATA / "ViText2SQL" / "data"                      # official VinAI release
VIPER = DATA / "ViPERSQL"
VIPER_VIT = VIPER / "dataset" / "ViText2SQL"            # word-level == official; std-level is ViPERSQL's own
OUT = VIR2 / "Ket_Qua"                                  # every result
VI_DB = OUT / "vi_database"
DB_OUT = OUT / "database"                               # pairs, name map, gold verification

SPLITS = ("train", "dev", "test")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def vit_split(split, level="word"):
    if level == "word":
        return load(VIT / "word-level" / f"{split}.json")
    if level == "std":
        return load(VIPER_VIT / "std-level" / f"{split}.json")
    raise ValueError(level)


def vit_tables(level="word"):
    p = VIT / "word-level" / "tables.json" if level == "word" else VIPER_VIT / "std-level" / "tables.json"
    return {t["db_id"]: t for t in load(p)}


def spider_tables():
    return {t["db_id"]: t for t in load(SPIDER / "tables.json")}


def spider_examples():
    out = []
    for f in ("train_spider.json", "train_others.json", "dev.json"):
        for i, ex in enumerate(load(SPIDER / f)):
            ex = dict(ex)
            ex["_src"] = f"{f}#{i}"
            out.append(ex)
    return out


def sql_key(db_id, sql):
    return db_id + "\x00" + json.dumps(sql, sort_keys=True, ensure_ascii=False)


VI_DIACRITIC = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.I)
STRING_LIT = re.compile(r'"([^"]*)"|\'([^\']*)\'')


def string_values(query):
    return [a or b for a, b in STRING_LIT.findall(query)]


_ZW = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)


def canon(name):
    """Canonical identifier: NFC, zero-width characters removed, lower-case.
    Used for the names stored in vi_database and for identifiers in every query."""
    import unicodedata
    return unicodedata.normalize("NFC", name).translate(_ZW).lower()


BARE_IDENT = re.compile(r"[^\W\d]\w*")
