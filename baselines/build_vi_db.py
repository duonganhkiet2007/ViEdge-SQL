"""Phần A: build Vietnamese SQLite databases for ViText2SQL (std-level names).

For every db_id: copy spider_data/database/<db>/<db>.sqlite to Ket_Qua/vi_database/<db>/<db>.sqlite and rename
tables / columns by POSITION (table i, column j) from Spider tables.json to ViPERSQL std-level tables.json.
Data is untouched. Names go through common.canon (NFC, no zero-width chars, lower-case; SQLite only folds ASCII case). Duplicate target names inside one
scope get a suffix _2, _3 ... and are logged.

Outputs:
  Ket_Qua/vi_database/<db>/<db>.sqlite
  Ket_Qua/database/vi_db_map.json      {db: {"tables": {vi: en_actual}, "columns": {vi_table: {vi_col: en_actual}}}}
  Ket_Qua/database/rename_collisions.json
  Ket_Qua/logs/build_vi_db.log (via tee)
"""
import json
import shutil
import sqlite3
import sys
from collections import Counter

from common import DB_OUT, SPIDER, VI_DB, canon, spider_tables, vit_tables


def q(name):
    return '"' + name.replace('"', '""') + '"'


def dedupe(names):
    """Lower-case and suffix duplicates. Returns (new_names, collisions)."""
    low = [canon(n) for n in names]
    seen, out, coll = Counter(), [], []
    for n in low:
        seen[n] += 1
        if seen[n] > 1:
            new = f"{n}_{seen[n]}"
            while new in low or new in out:
                new += "_"
            coll.append((n, new))
            out.append(new)
        else:
            out.append(n)
    return out, coll


def actual_schema(con):
    tabs = [r[0] for r in con.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%'")]
    return {t: [r[1] for r in con.execute(f"pragma table_info({q(t)})")] for t in tabs}


def counts(con, tables):
    return {t: con.execute(f"select count(*) from {q(t)}").fetchone()[0] for t in tables}


def build_one(db, sp, vt, log):
    src = SPIDER / "database" / db / f"{db}.sqlite"
    dst_dir = VI_DB / db
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{db}.sqlite"
    shutil.copyfile(src, dst)

    con = sqlite3.connect(dst)
    con.execute("pragma foreign_keys=OFF")
    con.execute("pragma legacy_alter_table=OFF")
    act = actual_schema(con)
    act_low = {t.lower(): t for t in act}
    before = counts(con, act)

    en_tabs = sp["table_names_original"]
    vi_tabs, tcoll = dedupe(vt["table_names_original"])
    collisions = [{"db": db, "scope": "table", "name": a, "renamed_to": b} for a, b in tcoll]

    # resolve Spider names to the real names stored in the sqlite file (case may differ)
    plan = []  # (actual_table, vi_table, [(actual_col, vi_col)])
    views = []  # sqlite_sequence is internal and cannot be renamed: expose it as a view with Vietnamese names
    for ti, en_t in enumerate(en_tabs):
        if en_t.lower() == "sqlite_sequence":
            pairs = [(c, canon(v)) for (t, c), (_, v) in zip(sp["column_names_original"], vt["column_names_original"]) if t == ti]
            views.append((vi_tabs[ti], pairs))
            log.append(f"{db}: sqlite_sequence exposed as view {vi_tabs[ti]!r} {pairs}")
            continue
        at = act_low.get(en_t.lower())
        if at is None:
            raise RuntimeError(f"{db}: table {en_t!r} from tables.json not in sqlite ({list(act)})")
        cols_low = {c.lower(): c for c in act[at]}
        en_cols = [c for (t, c) in sp["column_names_original"] if t == ti]
        vi_cols_raw = [c for (t, c) in vt["column_names_original"] if t == ti]
        vi_cols, ccoll = dedupe(vi_cols_raw)
        collisions += [{"db": db, "scope": f"column of {vi_tabs[ti]}", "name": a, "renamed_to": b} for a, b in ccoll]
        pairs = []
        for en_c, vi_c in zip(en_cols, vi_cols):
            ac = cols_low.get(en_c.lower())
            if ac is None:
                raise RuntimeError(f"{db}.{at}: column {en_c!r} not in sqlite ({act[at]})")
            pairs.append((ac, vi_c))
        extra = set(c.lower() for c in act[at]) - set(c.lower() for c in en_cols)
        if extra:
            log.append(f"{db}.{at}: sqlite has columns not in tables.json (kept as is): {sorted(extra)}")
        plan.append((at, vi_tabs[ti], pairs))
    extra_t = set(act_low) - set(t.lower() for t in en_tabs if t.lower() != "sqlite_sequence")
    if extra_t:
        log.append(f"{db}: sqlite has tables not in tables.json (kept as is): {sorted(extra_t)}")

    # two passes through temporary names so no rename ever hits a name that is still in use
    with con:
        for ti, (at, _, pairs) in enumerate(plan):
            for ci, (ac, _) in enumerate(pairs):
                con.execute(f"alter table {q(at)} rename column {q(ac)} to {q(f'__c{ci}__')}")
            for ci, (_, vc) in enumerate(pairs):
                con.execute(f"alter table {q(at)} rename column {q(f'__c{ci}__')} to {q(vc)}")
        for ti, (at, _, _) in enumerate(plan):
            con.execute(f"alter table {q(at)} rename to {q(f'__t{ti}__')}")
        for ti, (_, vtab, _) in enumerate(plan):
            con.execute(f"alter table {q(f'__t{ti}__')} rename to {q(vtab)}")
        for vname, pairs in views:
            cols = ", ".join(f"{q(c)} as {q(v)}" for c, v in pairs)
            con.execute(f"create view {q(vname)} as select {cols} from sqlite_sequence")

    # checks
    new = actual_schema(con)
    for at, vtab, pairs in plan:
        assert vtab in new, (db, vtab)
        got = [c.lower() for c in new[vtab]]
        for _, vc in pairs:
            assert vc in got, (db, vtab, vc)
    after = counts(con, new)
    ren = {at: vtab for at, vtab, _ in plan}
    for t, n in before.items():
        assert after[ren.get(t, t)] == n, (db, t, n, after[ren.get(t, t)])
    ok = con.execute("pragma integrity_check").fetchone()[0]
    assert ok == "ok", (db, ok)
    con.close()

    plan += [("sqlite_sequence", vname, pairs) for vname, pairs in views]
    dbmap = {"tables": {vtab: at for at, vtab, _ in plan},
             "columns": {vtab: {vc: ac for ac, vc in pairs} for at, vtab, pairs in plan}}
    return dbmap, collisions, sum(before.values())


def main():
    sp, vt = spider_tables(), vit_tables("std")
    assert sqlite3.sqlite_version_info >= (3, 26), sqlite3.sqlite_version
    VI_DB.mkdir(exist_ok=True)
    full_map, all_coll, log, failed = {}, [], [], []
    rows = 0
    for db in sorted(sp):
        try:
            m, c, n = build_one(db, sp[db], vt[db], log)
            full_map[db], rows = m, rows + n
            all_coll += c
        except Exception as e:  # report, do not guess
            failed.append((db, repr(e)))
    print(f"built {len(full_map)}/{len(sp)} databases, {rows} rows copied")
    for line in log:
        print("  note:", line)
    print(f"collisions renamed: {len(all_coll)}")
    for c in all_coll:
        print("  ", c)
    json.dump(full_map, open(DB_OUT / "vi_db_map.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(all_coll, open(DB_OUT / "rename_collisions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if failed:
        print("FAILED:")
        for f in failed:
            print("  ", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
