"""Self-consistency (CoT + execution-result majority vote) for a <base>_sc<N> run, e.g. cot_sc7.

Input : Ket_Qua/kaggle/<run>/responses_<split>.jsonl, {"i", "responses": [N texts], "finish_reasons", ...}
        (code/kaggle/kernel/vir2_generate.py: same CoT prompts, N samples at temperature 0.7, max_tokens 4096).
Per sample: the SQL ViPERSQL itself would keep (CoTStrategy._extract_reasoning_and_sql, then clean_sql_response),
            exactly as code/responses_to_sql.py does for the single-answer CoT run.
Vote (as OmniSQL's major_voting, train_and_evaluate/evaluate_bird.py): run every sample on the Vietnamese database
      (made runnable by the same Preparer as the scorer, read-only, 30 s timeout); skip samples that error; group the
      rest by frozenset(rows); the group with most votes wins, ties -> the group whose first member came first;
      its first SQL is the prediction. All N samples error -> sample 1 (OmniSQL picks one at random). Gold is not used.

Writes Ket_Qua/pred/<run>/pred_<split>.sql (voted), Ket_Qua/pred/<run>/samples/pred_<split>_s<k>.sql (each sample,
       for single-sample EX and pass@N) and prints vote statistics.
Usage (from VIR2/): ../.venv/bin/python code/vote_sc.py --run cot_sc7 --split dev
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, VI_DB, VIPER, vit_split, vit_tables  # noqa: E402
from sql_exec import Preparer, run_sql  # noqa: E402

sys.path.insert(0, str(VIPER))
from mint.strategies.base import BaseStrategy  # noqa: E402
from mint.strategies.cot import CoTStrategy  # noqa: E402

N = {"dev": 954, "test": 1908}


def extract(text):
    sql = CoTStrategy._extract_reasoning_and_sql(None, text or "")[1]
    return " ".join(BaseStrategy.clean_sql_response(None, sql).split())


def _init():
    global PREP
    PREP = Preparer(vit_tables("std"))


def _vote(args):
    i, db, sqls = args
    groups, order = {}, []          # result key -> [sample indices]
    n_err = 0
    for k, sql in enumerate(sqls):
        st, rows = run_sql(VI_DB / db / f"{db}.sqlite", PREP(sql, db)[0])
        if st != "ok":
            n_err += 1
            continue
        try:
            key = frozenset(rows)
        except TypeError:           # unhashable value: fall back to its text form
            key = frozenset(map(repr, rows))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(k)
    if not groups:
        return dict(i=i, pick=0, votes=0, n_groups=0, n_err=n_err)
    best = max(order, key=lambda g: len(groups[g]))   # max keeps the first of equal counts
    return dict(i=i, pick=groups[best][0], votes=len(groups[best]), n_groups=len(groups), n_err=n_err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=list(N))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    resp = {}
    for line in (OUT / "kaggle" / a.run / f"responses_{a.split}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            resp[r["i"]] = r
    missing = [i for i in range(N[a.split]) if i not in resp]
    if missing:
        sys.exit(f"{len(missing)} responses missing, first {missing[:10]}")
    n = len(resp[0]["responses"])
    sqls = [[extract(t) for t in resp[i]["responses"]] for i in range(N[a.split])]
    gold = vit_split(a.split, "word")
    with Pool(a.workers, initializer=_init) as pool:
        votes = pool.map(_vote, [(i, gold[i]["db_id"], sqls[i]) for i in range(N[a.split])], chunksize=4)

    out = OUT / "pred" / a.run
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / f"pred_{a.split}.sql").write_text("\n".join(sqls[v["i"]][v["pick"]] for v in votes) + "\n",
                                             encoding="utf-8")
    for k in range(n):
        (out / "samples" / f"pred_{a.split}_s{k + 1}.sql").write_text("\n".join(s[k] for s in sqls) + "\n",
                                                                     encoding="utf-8")
    json.dump(votes, open(out / f"votes_{a.split}.json", "w"))
    st = Counter()
    for i, v in enumerate(votes):
        st[f"winner_votes={v['votes']}"] += 1
        st["all_samples_error"] += v["n_groups"] == 0
        st["picked_not_sample_1"] += v["pick"] != 0
        st["request_error"] += bool(resp[i].get("error"))
        st["samples_cut_by_length"] += sum(fr == "length" for fr in resp[i]["finish_reasons"])
        st["samples_empty_sql"] += sum(not s for s in sqls[i])
    print(f"{a.run} {a.split}: {N[a.split]} questions x {n} samples -> {out}")
    print(f"  distinct SQL per question (mean): {sum(len(set(s)) for s in sqls) / len(sqls):.2f}")
    print(f"  result groups per question (mean): {sum(v['n_groups'] for v in votes) / len(votes):.2f}")
    for k, c in sorted(st.items()):
        print(f"  {k}: {c}")


if __name__ == "__main__":
    main()
