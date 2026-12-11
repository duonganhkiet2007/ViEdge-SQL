"""Pair every ViText2SQL question with its Spider original.

ViText2SQL keeps, for every db_id, exactly Spider's questions in Spider's order
(train_spider + train_others + dev). Pairing is therefore positional within a db_id;
it is verified by (a) equal parsed `sql`, or (b) the std-level gold query equal to the
Spider query token by token after mapping Vietnamese names back to English by schema position.
Writes Ket_Qua/database/pairs.json: {split: [{"i", "db_id", "spider_src", "spider_query", "how"}]}.
"""
import json
import re
from collections import defaultdict

from common import DB_OUT, SPLITS, spider_examples, spider_tables, sql_key, vit_split, vit_tables

TOK = re.compile(r'"[^"]*"|\'[^\']*\'|[^\s(),;]+|[(),]')


def toks(q):
    return [('"' + t[1:-1].lower() + '"') if t[0] in "\"'" else t.lower() for t in TOK.findall(q.strip().rstrip(";"))]


def name_map(vt, st):
    m = defaultdict(set)
    for a, b in zip(vt["table_names_original"], st["table_names_original"]):
        m[a.lower()].add(b.lower())
    for a, b in zip(vt["column_names_original"], st["column_names_original"]):
        m[a[1].lower()].add(b[1].lower())
    return m


def token_equal(vq, eq, m):
    a, b = toks(vq), toks(eq)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        xs, ys = x.split("."), y.split(".")
        if len(xs) != len(ys) or (len(xs) == 2 and xs[0] != ys[0]) or ys[-1] not in m.get(xs[-1], ()):
            return False
    return True


def main():
    spc = defaultdict(list)
    for ex in spider_examples():
        spc[ex["db_id"]].append(ex)
    spt, ts = spider_tables(), vit_tables("std")
    vc = defaultdict(list)
    for s in SPLITS:
        for i, (w, x) in enumerate(zip(vit_split(s, "word"), vit_split(s, "std"))):
            vc[x["db_id"]].append((s, i, w, x))
    out = {s: [None] * len(vit_split(s, "word")) for s in SPLITS}
    stats = defaultdict(lambda: defaultdict(int))
    for d, items in vc.items():
        assert len(items) == len(spc[d]), d
        m = name_map(ts[d], spt[d])
        for (s, i, w, x), e in zip(items, spc[d]):
            if sql_key(d, w["sql"]) == sql_key(d, e["sql"]):
                how = "sql_equal"
            elif token_equal(x["query"], e["query"], m):
                how = "token_equal"
            else:
                how = "position_only"
            stats[s][how] += 1
            out[s][i] = {"i": i, "db_id": d, "spider_src": e["_src"], "spider_query": e["query"], "how": how}
    for s in SPLITS:
        print(s, dict(stats[s]), "total", len(out[s]))
    DB_OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(DB_OUT / "pairs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(DB_OUT / "pairs_position_only.txt", "w", encoding="utf-8") as f:
        for s in SPLITS:
            std = vit_split(s, "std")
            for p in out[s]:
                if p["how"] == "position_only":
                    f.write(f"{s}\t{p['i']}\t{p['db_id']}\nVI\t{std[p['i']]['query']}\nEN\t{p['spider_query']}\n\n")


if __name__ == "__main__":
    main()
