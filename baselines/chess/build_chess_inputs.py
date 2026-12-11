"""CHESS, Pha 1 (CPU): everything CHESS needs, in the layout it reads, then one archive for the private Kaggle dataset.

1. CHESS source: clone data/CHESS (commit 3d6e835, read-only) to Ket_Qua/chess/CHESS and apply code/chess/chess_vitext.patch
   (Qwen engines, bge-m3 embeddings, config CHESS_IR_SS_CG_qwen.yaml; nothing else).
2. Databases: CHESS opens DB_ROOT_PATH/<data_mode>_databases/<db>/<db>.sqlite, so the Vietnamese databases used by
   dev/test (67) are copied to Ket_Qua/chess/db_root/dev_databases/. No database_description/ folder: ViText2SQL has no
   column descriptions, so the context vector DB is empty (as CHESS does for any DB without descriptions).
3. Data in BIRD format: Ket_Qua/chess/data/vitext_{dev,test}.json, one item per question in gold order:
   {question_id: i, db_id, question: std-level question (== VinAI syllable-level), evidence: "", SQL: std-level gold}
   (SQL is only used by CHESS's own evaluation node, never to choose the prediction).
4. CHESS's own preprocessing, unchanged, per database (src/preprocess.py with run_preprocess.sh's arguments:
   signature_size 100, n_gram 3, threshold 0.01): MinHash LSH of the database values + the (empty) context vector DB.
5. Ket_Qua/chess/chess_kaggle/{chess_db_root.tar.gz, vitext_{dev,test}.json, chess_vitext.patch, embed_server.py}: what goes to Kaggle.

Run (from VIR2/): ../.venv_chess/bin/python code/chess/build_chess_inputs.py
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA, OUT, VI_DB, vit_split  # noqa: E402

CHESS_SRC = DATA / "CHESS"
COMMIT = "3d6e835f858d26885d21d4bc0215aeecf855efbe"
WORK = OUT / "chess"
CHESS = WORK / "CHESS"
DB_ROOT = WORK / "db_root"
N = {"dev": 954, "test": 1908}


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def chess_source():
    if not CHESS.exists():
        sh(["git", "clone", "-q", str(CHESS_SRC), str(CHESS)])
        sh(["git", "-C", str(CHESS), "checkout", "-q", COMMIT])
        sh(["git", "-C", str(CHESS), "apply", str(HERE / "chess_vitext.patch")])
    (CHESS / ".env").write_text(f"DB_ROOT_PATH={DB_ROOT}\nINDEX_SERVER_HOST=127.0.0.1\nINDEX_SERVER_PORT=0\n"
                                "OPENAI_API_KEY=EMPTY\n")


def data_files():
    out = WORK / "data"
    out.mkdir(parents=True, exist_ok=True)
    db_ids = set()
    for split in ("dev", "test"):
        std = vit_split(split, "std")
        assert len(std) == N[split]
        items = [dict(question_id=i, db_id=x["db_id"], question=x["question"], evidence="", SQL=x["query"])
                 for i, x in enumerate(std)]
        db_ids |= {x["db_id"] for x in items}
        json.dump(items, open(out / f"vitext_{split}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{split}: {len(items)} questions -> {out / f'vitext_{split}.json'}")
    return sorted(db_ids)


def databases(db_ids):
    for db in db_ids:
        d = DB_ROOT / "dev_databases" / db
        d.mkdir(parents=True, exist_ok=True)
        if not (d / f"{db}.sqlite").exists():
            shutil.copyfile(VI_DB / db / f"{db}.sqlite", d / f"{db}.sqlite")


def preprocess(db_ids):
    logs = WORK / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for k, db in enumerate(db_ids):
        d = DB_ROOT / "dev_databases" / db
        if (d / "preprocessed" / f"{db}_lsh.pkl").exists() and (d / "context_vector_db").exists():
            continue
        t0 = time.time()
        with open(logs / f"preprocess_{db}.log", "w") as log:
            r = subprocess.run([sys.executable, "-u", "src/preprocess.py", "--db_root_directory",
                                str(DB_ROOT / "dev_databases"), "--signature_size", "100", "--n_gram", "3",
                                "--threshold", "0.01", "--db_id", db, "--verbose", "False"],
                               cwd=CHESS, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode or not (d / "preprocessed" / f"{db}_lsh.pkl").exists():
            sys.exit(f"preprocess failed for {db}: see {logs / f'preprocess_{db}.log'}")
        print(f"  [{k + 1}/{len(db_ids)}] {db} {time.time() - t0:.0f}s", flush=True)


def package():
    pk = WORK / "chess_kaggle"
    if pk.exists():
        shutil.rmtree(pk)
    pk.mkdir(parents=True)
    for f in (WORK / "data").glob("*.json"):  # flat: no sub-folders in the Kaggle dataset
        shutil.copyfile(f, pk / f.name)
    shutil.copyfile(HERE / "chess_vitext.patch", pk / "chess_vitext.patch")
    shutil.copyfile(HERE / "embed_server.py", pk / "embed_server.py")
    with tarfile.open(pk / "chess_db_root.tar.gz", "w:gz") as tar:
        tar.add(DB_ROOT, arcname="chess_db_root")
    print(f"package -> {pk} ({sum(f.stat().st_size for f in pk.rglob('*') if f.is_file()) / 1e6:.0f} MB)")


def main():
    chess_source()
    db_ids = data_files()
    databases(db_ids)
    print(f"{len(db_ids)} databases in {DB_ROOT / 'dev_databases'}")
    preprocess(db_ids)
    package()


if __name__ == "__main__":
    main()
