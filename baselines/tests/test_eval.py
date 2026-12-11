"""Unit tests for the vi_database scorer. Run (from VIR2/): ../.venv/bin/python -m pytest code/tests -q"""
import sqlite3
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import VI_DB, vit_split, vit_tables  # noqa: E402
from sql_exec import Preparer, exec_match, run_sql  # noqa: E402

PREP = Preparer(vit_tables("std"))


def em(db, gold, pred, **kw):
    g, _ = PREP(gold, db)
    p, _ = PREP(pred, db)
    return exec_match(VI_DB / db / f"{db}.sqlite", g, p, **kw)


ARCH = 'select count ( * ) from kiến_trúc_sư where giới_tính = "female"'


def test_architecture_question_is_in_data():
    qs = [x for s in ("train", "dev", "test") for x in vit_split(s, "word")
          if x["db_id"] == "architecture" and x["question"].startswith("Có tất_cả bao_nhiêu kiến_trúc_sư nữ")]
    assert qs and qs[0]["query"] == ARCH


def test_correct_sql_matches_even_if_written_differently():
    assert em("architecture", ARCH, "SELECT COUNT(id) FROM kiến_trúc_sư WHERE giới_tính='female';")["match"]


def test_vietnamese_value_does_not_match():
    r = em("architecture", ARCH, 'select count(*) from kiến_trúc_sư where giới_tính = "nữ"')
    assert r["pred_ok"] and not r["match"]


def test_missing_where_does_not_match():
    assert not em("architecture", ARCH, "select count(*) from kiến_trúc_sư")["match"]


def test_unknown_table_is_wrong():
    r = em("architecture", ARCH, "select count(*) from kiến_trúc_sư_nữ")
    assert not r["pred_ok"] and not r["match"]


def test_word_level_spaced_names_are_accepted():
    gold = "select t1.id_kiến_trúc_sư from cầu as t1"
    assert em("architecture", gold, "select t1.id kiến_trúc_sư from cầu as t1")["match"]


def test_odd_names_are_quoted():
    g, fixes = PREP("select tên from vận_động_viên_bơi order by 100_mét", "swimming")
    assert '"100_mét"' in g and "quoted_odd_name" in fixes
    assert run_sql(VI_DB / "swimming" / "swimming.sqlite", g)[0] == "ok"


def test_nfd_and_uppercase_identifiers():
    pred = unicodedata.normalize("NFD", "SELECT COUNT(*) FROM Kiến_Trúc_Sư WHERE Giới_Tính = 'female'")
    assert em("architecture", ARCH, pred)["match"]


def test_string_literals_are_not_touched():
    p, _ = PREP("select * from kiến_trúc_sư where tên = 'Frank LLOYD wright'", "architecture")
    assert "'Frank LLOYD wright'" in p


def test_column_order_and_distinct():
    gold = "select tên , quốc_tịch from kiến_trúc_sư"
    assert em("architecture", gold, "select quốc_tịch , tên from kiến_trúc_sư")["match"]
    assert em("architecture", gold, "select distinct tên , quốc_tịch from kiến_trúc_sư")["match"]  # DISTINCT removed (test-suite default)


def test_order_matters_only_with_order_by():
    gold = "select tên from kiến_trúc_sư order by tên"
    assert not em("architecture", gold, "select tên from kiến_trúc_sư order by tên desc")["match"]
    assert em("architecture", "select tên from kiến_trúc_sư", "select tên from kiến_trúc_sư order by tên desc")["match"]


def test_database_is_read_only():
    path = VI_DB / "architecture" / "architecture.sqlite"
    st, msg = run_sql(path, "drop table kiến_trúc_sư")
    assert st == "err"
    assert sqlite3.connect(path).execute("select count(*) from kiến_trúc_sư").fetchone()[0] > 0


def test_timeout_interrupts():
    db = VI_DB / "soccer_1" / "soccer_1.sqlite"
    st, msg = run_sql(db, "select count(*) from cầu_thủ a, cầu_thủ b, cầu_thủ c", timeout=1)
    assert (st, msg) == ("err", "timeout")


def test_empty_prediction_is_wrong():
    assert not em("architecture", ARCH, "")["match"]
