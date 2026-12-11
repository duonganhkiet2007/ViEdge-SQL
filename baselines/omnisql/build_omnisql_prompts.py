"""OmniSQL, Pha 1: build OmniSQL's own dev/test prompts for ViText2SQL on the Vietnamese databases (CPU).

OmniSQL's code is used UNCHANGED (data/OmniSQL, commit recorded in the meta file):
  * build_contents_index.build_content_index  -> one BM25 (Lucene, pyserini 0.22.1) index of every
    non-numeric string value <= 40 chars per database;
  * process_dataset.py --source spider --mode dev --value_limit_num 2 --db_content_index_path ...
    (exactly the arguments of OmniSQL's process_dataset.sh for Spider dev): full schema as CREATE TABLE,
    2 sampled values per column + values retrieved by BM25 over question n-grams (1..8) and kept when
    > 85% of the value appears in the question, at most 6 values per column, OmniSQL's prompt template.

What this script supplies (the only adaptation to ViText2SQL):
  input  : {db_id, question, query} per item. question = ViPERSQL std-level question (identical to VinAI's
           syllable-level release: no word-segmentation underscores, same text the ViPERSQL baselines got);
           query = VinAI word-level gold (not used by OmniSQL in dev/test mode).
  tables : a tables.json whose table_names_original / column_names_original are the names actually stored in
           Ket_Qua/vi_database (std-level names after common.canon, duplicates suffixed _2 as build_vi_db did),
           column_names (OmniSQL's column comment when it differs) = std-level column_names through
           common.canon; column_types, primary/foreign keys from ViPERSQL std-level tables.json, by position. Every name is checked against the SQLite file.
Output : Ket_Qua/prompts/<run>/prompts_<split>.jsonl  {"i", "db_id", "question", "prompt"} (+ .meta.json)
         Ket_Qua/omnisql/{input,db_contents_index}/   intermediate files (derived from the DBs: do not share)

Variants for the "how much does the score move" study (2026-12-07), same OmniSQL code and arguments:
  --lang en     the SAME questions in their original English (Spider question via Ket_Qua/database/pairs.json),
                on Spider's English databases and tables.json; own BM25 indexes in Ket_Qua/omnisql/db_contents_index_en.
  --lang en --vi-question   Vietnamese question (std, clean) on the English Spider schema/databases: splits the
                language drop into "question language" and "schema language".
  --noise TYPE  the Vietnamese setting with the question replaced by its noisy copy (Ket_Qua/noise/<TYPE>/<split>.jsonl:
                TYPE = nodau | viettat | golo from code/noise_vi_v1.py, v2/<type> from code/noise_vi.py v2); databases, tables and indexes as the clean Vietnamese run.

  --dataset multispider  MultiSpider-VI dev (Dou et al. 2023, "with_English_value" release, copied to
                data/multispider_vi/): 1034 Vietnamese questions = Spider dev translated, on Spider's English
                databases. Split name "msdev". --lang en: the Spider dev English question; --lang en --vi-question:
                the MultiSpider Vietnamese question (MultiSpider's own setting). Spider dev is not in OmniSQL's
                training data (Spider train is).

Run (from VIR2/, needs the pyserini env and Java 11):
  ../.venv_omnisql/bin/python code/omnisql/build_omnisql_prompts.py [--run omnisql_greedy] [--limit 20]
  ../.venv_omnisql/bin/python code/omnisql/build_omnisql_prompts.py --run omnisql_en_greedy --lang en --splits test
  ../.venv_omnisql/bin/python code/omnisql/build_omnisql_prompts.py --run omnisql_nodau_greedy --noise nodau --splits test
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA, DB_OUT, OUT, SPIDER, VI_DB, canon, load, spider_examples, vit_split, vit_tables  # noqa: E402
from build_vi_db import dedupe  # noqa: E402  (the exact renaming used to build vi_database)

OMNI = DATA / "OmniSQL"
OMNI_TE = OMNI / "train_and_evaluate"
WORK = OUT / "omnisql"
N = {"dev": 954, "test": 1908, "msdev": 1034}
MULTISPIDER = DATA / "multispider_vi" / "with_english_value"


def vi_tables(db_ids):
    """tables.json entries whose *_original names are the names stored in vi_database."""
    out = []
    std = vit_tables("std")
    for db in sorted(db_ids):
        t = json.loads(json.dumps(std[db]))
        tabs, _ = dedupe(t["table_names_original"])
        cols = [[-1, "*"]]
        for ti in range(len(tabs)):
            names, _ = dedupe([c for (tj, c) in t["column_names_original"] if tj == ti])
            cols += [[ti, c] for c in names]
        assert [c[0] for c in cols] == [c[0] for c in t["column_names_original"]], db
        t["table_names_original"], t["column_names_original"] = tabs, cols
        t["column_names"] = [[tj, canon(c)] for tj, c in t["column_names"]]  # NFC, no zero-width chars
        con = sqlite3.connect(f"file:{VI_DB / db / (db + '.sqlite')}?mode=ro", uri=True)
        for ti, tab in enumerate(tabs):
            have = {r[1].lower() for r in con.execute(f'pragma table_info("{tab}")')}
            if not have:
                sys.exit(f"{db}: table {tab!r} not in vi_database")
            miss = [c for (tj, c) in cols if tj == ti and c.lower() not in have]
            if miss:
                sys.exit(f"{db}.{tab}: columns {miss} not in vi_database")
        con.close()
        out.append(t)
    return out


def build_indexes(db_ids, index_root, py, db_root=VI_DB):
    """OmniSQL's build_content_index, unchanged, one Lucene index per database (skips ones already built)."""
    sys.path.insert(0, str(OMNI_TE))
    os.environ["PATH"] = str(Path(py).parent) + os.pathsep + os.environ["PATH"]  # its os.system("python -m pyserini...")
    from build_contents_index import build_content_index
    tmp = WORK / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(tmp)  # it writes ./data/temp_db_index/contents.json
    try:
        for k, db in enumerate(sorted(db_ids)):
            idx = index_root / db
            if (idx / "segments_1").exists() or any(idx.glob("segments_*")):
                continue
            log = WORK / "logs" / f"index_{db}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "w") as f:
                fd_out, fd_err = os.dup(1), os.dup(2)
                os.dup2(f.fileno(), 1)
                os.dup2(f.fileno(), 2)
                try:
                    build_content_index(str(db_root / db / f"{db}.sqlite"), str(idx))
                finally:
                    sys.stdout.flush()
                    os.dup2(fd_out, 1)
                    os.dup2(fd_err, 2)
            if not any(idx.glob("segments_*")):
                sys.exit(f"index for {db} not built, see {log}")
            print(f"  index {k + 1}/{len(db_ids)} {db}", flush=True)
    finally:
        os.chdir(cwd)


def java_home():
    """pyjnius needs JAVA_HOME (the server has a Java 11 JRE, no javac)."""
    if not os.environ.get("JAVA_HOME"):
        os.environ["JAVA_HOME"] = str(Path(os.path.realpath(subprocess.run(
            ["which", "java"], capture_output=True, text=True).stdout.strip())).parents[1])


def main():
    java_home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="omnisql_greedy")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke test; not for scoring)")
    ap.add_argument("--lang", default="vi", choices=["vi", "en"])
    ap.add_argument("--noise", default=None, help="noise type of code/noise_vi.py (Vietnamese only)")
    ap.add_argument("--vi-question", action="store_true", help="with --lang en: keep the Vietnamese question")
    ap.add_argument("--dataset", default="vitext2sql", choices=["vitext2sql", "multispider"])
    a = ap.parse_args()
    if a.dataset == "multispider":
        assert a.lang == "en" and not a.noise, "MultiSpider-VI runs on the English Spider databases"
        a.splits = ["msdev"]
    py = sys.executable
    assert not (a.lang == "en" and a.noise), "--noise is for the Vietnamese questions"
    assert not a.vi_question or a.lang == "en", "--vi-question goes with --lang en"
    inp, index_root = WORK / "input", WORK / ("db_contents_index_en" if a.lang == "en" else "db_contents_index")
    db_root = SPIDER / "database" if a.lang == "en" else VI_DB
    if a.lang == "en":
        pairs, spider = load(DB_OUT / "pairs.json"), {x["_src"]: x for x in spider_examples()}
    inp.mkdir(parents=True, exist_ok=True)
    outd = OUT / "prompts" / a.run
    outd.mkdir(parents=True, exist_ok=True)

    data = {}
    for split in a.splits:
        if split == "msdev":
            sp, ms = load(SPIDER / "dev.json"), load(MULTISPIDER / "dev_vi.json")
            assert len(sp) == len(ms) == N[split]
            items = []
            for s, m in zip(sp, ms):
                assert s["db_id"] == m["db_id"] and s["query"] == m["query"]
                items.append(dict(db_id=s["db_id"], question=m["question"] if a.vi_question else s["question"],
                                  query=s["query"]))
            data[split] = items[: a.limit] if a.limit else items
            continue
        std, word = vit_split(split, "std"), vit_split(split, "word")
        assert len(std) == len(word) == N[split]
        items = [dict(db_id=s["db_id"], question=s["question"], query=w["query"]) for s, w in zip(std, word)]
        if a.lang == "en":
            items = []
            for k, pr in enumerate(pairs[split]):
                ex = spider[pr["spider_src"]]
                assert pr["i"] == k and ex["db_id"] == pr["db_id"] == std[k]["db_id"], (split, k)
                q = std[k]["question"] if a.vi_question else ex["question"]
                items.append(dict(db_id=ex["db_id"], question=q, query=pr["spider_query"]))
        if a.noise:
            noisy = [json.loads(l) for l in open(OUT / "noise" / a.noise / f"{split}.jsonl", encoding="utf-8")]
            assert [n["i"] for n in noisy] == list(range(len(items)))
            for x, n in zip(items, noisy):
                assert n["db_id"] == x["db_id"]
                x["question"] = n["noisy"]
        data[split] = items[: a.limit] if a.limit else items
    db_ids = sorted({x["db_id"] for items in data.values() for x in items})
    if a.lang == "en":
        tables = SPIDER / "tables.json"            # Spider's own, unchanged
    else:
        tables = inp / "tables_vi.json"
        json.dump(vi_tables(db_ids), open(tables, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(db_ids)} databases; tables -> {tables}", flush=True)

    t0 = time.time()
    build_indexes(db_ids, index_root, py, db_root)
    print(f"BM25 indexes ready ({time.time() - t0:.0f}s)", flush=True)

    commit = subprocess.run(["git", "-C", str(OMNI), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for split, items in data.items():
        tag = f"{split}_viq_en" if a.vi_question else f"{split}_en" if a.lang == "en" else f"{split}_{a.noise.replace('/', '_')}" if a.noise else split
        src = inp / f"{tag}.json"
        json.dump(items, open(src, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        processed = inp / f"{tag}_processed.json"
        cmd = [py, "process_dataset.py", "--input_data_file", str(src), "--output_data_file", str(processed),
               "--db_path", str(db_root), "--tables", str(tables), "--source", "spider", "--mode", "dev",
               "--value_limit_num", "2", "--db_content_index_path", str(index_root)]
        print("$", " ".join(cmd), flush=True)
        t1 = time.time()
        with open(WORK / "logs" / f"process_dataset_{tag}.log", "w") as log:
            r = subprocess.run(cmd, cwd=OMNI_TE, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            sys.exit(f"process_dataset.py failed, see {WORK / 'logs' / f'process_dataset_{tag}.log'}")
        res = load(processed)
        assert len(res) == len(items), (len(res), len(items))
        out = outd / f"prompts_{split}.jsonl"
        with open(out, "w", encoding="utf-8") as f:
            for i, (x, r) in enumerate(zip(items, res)):
                assert r["output_seq"] == x["query"]
                f.write(json.dumps(dict(i=i, db_id=x["db_id"], question=x["question"], prompt=r["input_seq"]),
                                   ensure_ascii=False) + "\n")
        n_rel = sum("example: [" in r["input_seq"] for r in res)
        meta = dict(run=a.run, method="OmniSQL prompt (process_dataset.py, unchanged)", omnisql_commit=commit,
                    split=split, n=len(items), limit=a.limit, question_level=("MultiSpider-VI question (with_English_value)" if split == "msdev" and a.vi_question else
                                    "Spider dev English question" if split == "msdev" else
                                    "std Vietnamese question on the English schema" if a.vi_question else
                                    "Spider English original (pairs.json)" if a.lang == "en" else
                                    f"std, noisy copy: Ket_Qua/noise/{a.noise} ({'code/noise_vi.py v2' if a.noise.startswith('v2/') else 'code/noise_vi_v1.py'})" if a.noise else
                                    "std (== VinAI syllable-level)"),
                    db=str(db_root.relative_to(DATA.parent)) if a.lang == "en" else "Ket_Qua/vi_database",
                    tables=str(tables), lang=a.lang, noise=a.noise,
                    args="--source spider --mode dev --value_limit_num 2 --db_content_index_path (BM25, pyserini)",
                    seconds=round(time.time() - t1), prompts_with_values=n_rel,
                    note="prompt = one user message; the chat template is applied by the model server")
        json.dump(meta, open(outd / f"prompts_{split}.meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{a.run} {split}: {len(items)} prompts -> {out} ({time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
