"""MAC-SQL, Pha 1 (CPU): everything MAC-SQL needs, in the layout its run.py reads (Spider mode), then the files for the
private Kaggle dataset.

1. MAC-SQL source: clone data/MAC-SQL (commit 31a9df5, read-only) to Ket_Qua/macsql/MAC-SQL and apply
   code/macsql/macsql_vitext.patch (model call -> Qwen3.5-9B on a local vLLM server; nothing else).
2. Data in Spider format (run.py --dataset_name spider): Ket_Qua/macsql/data/vitext_{dev,test}.json, gold order,
   {db_id, question: std-level question (== VinAI syllable-level, as every baseline), query: std-level gold,
    sql: the official word-level parsed `sql`}. run.py reads `sql` only for eval_hardness (difficulty label in the
   output) and `query` only as `ground_truth` in the logs; neither reaches a prompt.
3. Schema: the Vietnamese Spider-style tables.json already built and checked against the SQLite files for OmniSQL
   (Ket_Qua/omnisql/input/tables_vi.json, 67 databases). MAC-SQL's Selector reads table/column names from it and the
   value examples from the databases.
4. Databases: the 67 databases used by dev/test, <db>/<db>.sqlite (MAC-SQL's layout), archived for Kaggle.
5. Ket_Qua/macsql/macsql_kaggle/{macsql_db.tar.gz, tables_vi.json, vitext_dev.json, vitext_test.json,
   macsql_vitext.patch, run_shards.py}: what goes to the private Kaggle dataset.

Run (from VIR2/): ../.venv/bin/python code/macsql/build_macsql_inputs.py
"""
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA, OUT, VI_DB, vit_split  # noqa: E402

SRC = DATA / "MAC-SQL"
COMMIT = "31a9df5e0d520be4769be57a4b9022e5e34a14f4"
WORK = OUT / "macsql"
TABLES = OUT / "omnisql" / "input" / "tables_vi.json"
N = {"dev": 954, "test": 1908}


def sh(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True)


def source():
    code = WORK / "MAC-SQL"
    if not code.exists():
        sh(["git", "clone", "-q", str(SRC), str(code)])
        sh(["git", "-C", str(code), "checkout", "-q", COMMIT])
        sh(["git", "-C", str(code), "apply", str(HERE / "macsql_vitext.patch")])


def data_files():
    out = WORK / "data"
    out.mkdir(parents=True, exist_ok=True)
    db_ids = set()
    for split in ("dev", "test"):
        std, word = vit_split(split, "std"), vit_split(split, "word")
        assert len(std) == len(word) == N[split]
        items = []
        for s, w in zip(std, word):
            assert s["db_id"] == w["db_id"]
            items.append(dict(db_id=s["db_id"], question=s["question"], query=s["query"], sql=w["sql"]))
        db_ids |= {x["db_id"] for x in items}
        json.dump(items, open(out / f"vitext_{split}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{split}: {len(items)} questions -> {out / f'vitext_{split}.json'}")
    return sorted(db_ids)


def schema(db_ids):
    tables = json.load(open(TABLES, encoding="utf-8"))
    have = {t["db_id"] for t in tables}
    assert set(db_ids) <= have, sorted(set(db_ids) - have)
    tables = [t for t in tables if t["db_id"] in set(db_ids)]
    json.dump(tables, open(WORK / "data" / "tables_vi.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"tables_vi.json: {len(tables)} databases")


def package(db_ids):
    pk = WORK / "macsql_kaggle"
    if pk.exists():
        shutil.rmtree(pk)
    pk.mkdir(parents=True)
    for f in (WORK / "data").glob("*.json"):
        shutil.copyfile(f, pk / f.name)
    shutil.copyfile(HERE / "macsql_vitext.patch", pk / "macsql_vitext.patch")
    shutil.copyfile(HERE / "run_shards.py", pk / "run_shards.py")
    with tarfile.open(pk / "macsql_db.tar.gz", "w:gz") as tar:
        for db in db_ids:
            tar.add(VI_DB / db / f"{db}.sqlite", arcname=f"vi_db/{db}/{db}.sqlite")
    print(f"package -> {pk} ({sum(f.stat().st_size for f in pk.iterdir()) / 1e6:.1f} MB)")


def main():
    source()
    db_ids = data_files()
    schema(db_ids)
    package(db_ids)


if __name__ == "__main__":
    main()
