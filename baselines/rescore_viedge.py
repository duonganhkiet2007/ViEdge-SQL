"""Rescore the team method (ViEdge-SQL / DAIL-SQL-Vi pipeline, phongnh) with this repo's scorer (code/eval_ex.py).

The team pipeline ran on its own Vietnamese SQLite build (dail_sql_vi/data/processed, scripts/build_vi_sqlite.py):
same Spider data, same table/column ORDER as ViText2SQL, but its own SQL-safe names (norm_ident: "-" -> "_",
leading digit -> "c_", keyword -> "_vn", ...). 35 of the 67 dev/test databases have at least one name that differs
from vi_database's std-level names (e.g. id_sê_ri_phim vs "id_sê-ri_phim", c_100_mét vs "100_mét").
So each predicted SQL is first rewritten name-by-name (by position: table i / column j of the same database; outside
string literals; ambiguous names left alone), then scored by eval_ex.py exactly like every baseline.
Nothing else is changed. The team's files are only read.

Input : <results>/{qwen3_5_9b_multi_gen_v2_pot2/preds_dev_<run>.sql, vitext2sql_test_final_maj7/preds_test_maj7.sql, ...}
        (one "SQL<TAB>db_id" per line, gold order; db_id checked against the gold)
Output: Ket_Qua/pred/<name>/pred_<split>.sql (renamed), then score with eval_ex.py (see score_viedge.sh)
Usage (from VIR2/): ../.venv/bin/python code/rescore_viedge.py
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BARE_IDENT, OUT, vit_split, vit_tables  # noqa: E402
from sql_exec import _segments  # noqa: E402

TEAM = Path(__file__).resolve().parents[1]   # repo root (team pipeline: src/, data/processed/, results/)
RES = TEAM / "results"
RUNS = {   # name in this repo -> {split: team prediction file}
    "viedge_maj7": {"dev": RES / "qwen3_5_9b_multi_gen_v2_pot2" / "preds_dev_maj7.sql",
                    "test": RES / "vitext2sql_test_final_maj7" / "preds_test_maj7.sql"},
    "viedge_dc_greedy": {"dev": RES / "qwen3_5_9b_multi_gen_v2_pot2" / "preds_dev_dc_greedy.sql",
                         "test": RES / "qwen3_5_9b_multi_gen_v2_pot2" / "preds_test_dc_greedy.sql"},
}


def nfc(s):
    return unicodedata.normalize("NFC", s.lower())


def name_maps():
    theirs = {t["db_id"]: t for t in json.load(open(TEAM / "data" / "processed" / "tables.json", encoding="utf-8"))}
    maps = {}
    for db, o in vit_tables("std").items():
        t = theirs[db]
        assert len(t["table_names_original"]) == len(o["table_names_original"]), db
        assert len(t["column_names_original"]) == len(o["column_names_original"]), db
        pairs = list(zip(t["table_names_original"], o["table_names_original"]))
        pairs += [(a[1], b[1]) for a, b in zip(t["column_names_original"], o["column_names_original"]) if a[0] >= 0]
        m = {}
        for a, b in pairs:
            a, b = nfc(a), nfc(b)
            if a != b:
                m[a] = None if a in m and m[a] != b else b     # None = ambiguous, left alone
        maps[db] = {k: v for k, v in m.items() if v}
    return maps


def rename(sql, m):
    if not m:
        return sql, 0
    pat = re.compile(r"(?<![\w\"])(" + "|".join(re.escape(k) for k in sorted(m, key=len, reverse=True)) + r")(?![\w\"])")
    out, n = [], 0
    for kind, text in _segments(unicodedata.normalize("NFC", sql)):
        if kind == "code":
            text, k = pat.subn(lambda mm: m[mm.group(1)] if BARE_IDENT.fullmatch(m[mm.group(1)])
                               else f'"{m[mm.group(1)]}"', text.lower())
            n += k
        out.append(text)
    return "".join(out), n


def main():
    maps = name_maps()
    print(f"databases with renamed names: {sum(bool(v) for v in maps.values())}, "
          f"renames: {sum(len(v) for v in maps.values())}")
    for name, files in RUNS.items():
        for split, f in files.items():
            gold = vit_split(split, "word")
            lines = f.read_text(encoding="utf-8").rstrip("\n").split("\n")
            assert len(lines) == len(gold), (f, len(lines))
            preds, changed = [], 0
            for line, g in zip(lines, gold):
                sql, db = line.rsplit("\t", 1)
                assert db == g["db_id"], (f, db, g["db_id"])
                sql, n = rename(" ".join(sql.split()), maps[db])
                preds.append(sql)
                changed += n > 0
            out = OUT / "pred" / name / f"pred_{split}.sql"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("\n".join(preds) + "\n", encoding="utf-8")
            print(f"{name} {split}: {len(preds)} predictions, {changed} renamed -> {out}")


if __name__ == "__main__":
    main()
