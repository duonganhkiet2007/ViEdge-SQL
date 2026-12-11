"""Bước 0: re-check the 'known facts' about ViText2SQL / Spider before building anything.

Prints every number; collects mismatches with the expected value and exits 1 if any.
"""
import sys
from collections import Counter, defaultdict

from common import (OUT, SPIDER, SPLITS, VI_DIACRITIC, VIT, spider_examples, spider_tables,
                    sql_key, string_values, vit_split, vit_tables)

problems = []


def expect(name, got, want):
    ok = got == want
    print(f"  [{'OK ' if ok else 'XX '}] {name}: {got}" + ("" if ok else f"   (expected {want})"))
    if not ok:
        problems.append(f"{name}: got {got}, expected {want}")


def schema_shape(t):
    return dict(
        n_tables=len(t["table_names_original"]),
        col_tables=[c[0] for c in t["column_names_original"]],
        pk=t["primary_keys"],
        fk=sorted(map(tuple, t["foreign_keys"])),
        types=t["column_types"],
    )


def main():
    print("== 1. Split sizes (word-level, official VinAI release)")
    want = {"train": (6831, 99), "dev": (954, 25), "test": (1908, 42)}
    word = {s: vit_split(s, "word") for s in SPLITS}
    std = {s: vit_split(s, "std") for s in SPLITS}
    for s in SPLITS:
        expect(f"{s} n_questions", len(word[s]), want[s][0])
        expect(f"{s} n_db", len({x['db_id'] for x in word[s]}), want[s][1])
    dbs = [set(x["db_id"] for x in word[s]) for s in SPLITS]
    expect("db overlap between splits", len((dbs[0] & dbs[1]) | (dbs[0] & dbs[2]) | (dbs[1] & dbs[2])), 0)
    gold_lines = (VIT / "word-level" / "test_gold.sql").read_text(encoding="utf-8").rstrip("\n").split("\n")
    expect("test_gold.sql lines", len(gold_lines), 1908)
    expect("test_gold.sql == test.json query/db", sum(l.split("\t")[0].strip() == x["query"].strip() and l.split("\t")[1] == x["db_id"]
                                                    for l, x in zip(gold_lines, word["test"])), 1908)

    print("== 2. std-level (ViPERSQL) aligned with word-level")
    for s in SPLITS:
        expect(f"{s} std n", len(std[s]), len(word[s]))
        expect(f"{s} std same db_id by position", sum(a["db_id"] == b["db_id"] for a, b in zip(std[s], word[s])), len(word[s]))
        expect(f"{s} std question == word question with _ -> space",
               sum(a["question"] == b["question"].replace("_", " ") for a, b in zip(std[s], word[s])), len(word[s]))

    print("== 3. tables.json: positional alignment with Spider")
    sp, tw, ts = spider_tables(), vit_tables("word"), vit_tables("std")
    expect("n_db spider/word/std", (len(sp), len(tw), len(ts)), (166, 166, 166))
    expect("same db_id set", set(sp) == set(tw) == set(ts), True)
    for name, tv in (("word", tw), ("std", ts)):
        expect(f"{name}: dbs with identical shape (tables, col->table, pk, fk, types)",
               sum(schema_shape(sp[d]) == schema_shape(tv[d]) for d in sp), 166)
    expect("word: table_names == table_names_original (all dbs)",
           sum(t["table_names"] == t["table_names_original"] for t in tw.values()), 166)
    expect("word: column_names == column_names_original (all dbs)",
           sum(t["column_names"] == t["column_names_original"] for t in tw.values()), 166)
    n_space = sum(" " in n for t in tw.values() for n in t["table_names_original"] + [c[1] for c in t["column_names_original"]])
    print(f"  [info] word-level names containing a space: {n_space} (prompt said ~3652)")
    n_space_std = sum(" " in n for t in ts.values() for n in t["table_names_original"] + [c[1] for c in t["column_names_original"]])
    expect("std-level names containing a space", n_space_std, 0)

    print("== 4. Name collisions after translation (case-insensitive)")
    for name, tv in (("word", tw), ("std", ts)):
        coll = []
        for d, t in tv.items():
            tn = [n.lower() for n in t["table_names_original"]]
            for n, c in Counter(tn).items():
                if c > 1:
                    coll.append((d, "table", n))
            per = defaultdict(list)
            for ti, cn in t["column_names_original"]:
                if ti >= 0:
                    per[ti].append(cn.lower())
            for ti, cols in per.items():
                for n, c in Counter(cols).items():
                    if c > 1:
                        coll.append((d, f"column in {t['table_names_original'][ti]}", n))
        print(f"  [info] {name}: {len(coll)} collisions (prompt said 5 for word): {coll}")

    print("== 5. sqlite files present for every db_id")
    missing = [d for d in sp if not (SPIDER / "database" / d / f"{d}.sqlite").exists()]
    expect("missing sqlite", missing, [])

    print("== 6. String values in gold SQL (word-level)")
    tot = 0
    for s in SPLITS:
        vals = [v for x in word[s] for v in string_values(x["query"])]
        vi = sum(bool(VI_DIACRITIC.search(v)) for v in vals)
        tot += len(vals)
        print(f"  [info] {s}: {len(vals)} string values, {vi} with Vietnamese diacritics")
        expect(f"{s} values with diacritics", vi, 0)
    print(f"  [info] total string values {tot} (prompt said 5284: train 3994, dev 245, test 1045)")

    print("== 7. Pair every ViText2SQL question with a Spider question (db_id + parsed sql)")
    idx = defaultdict(list)
    for ex in spider_examples():
        idx[sql_key(ex["db_id"], ex["sql"])].append(ex)
    for s in SPLITS:
        hit = sum(bool(idx.get(sql_key(x["db_id"], x["sql"]))) for x in word[s])
        print(f"  [info] {s}: paired {hit}/{len(word[s])}")

    OUT.mkdir(exist_ok=True)
    if problems:
        print("\nMISMATCHES:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
