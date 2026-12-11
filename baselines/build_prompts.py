"""Pha 1: build the exact prompts of one ViPERSQL method, without calling an LLM.

Methods (ViPERSQL settings, unchanged; K = 3 examples, std-level, as in the ViR2 run):
  vir2      few-shot, ViR2Selector  (PhoBERT top-M=50 -> POS beam search B=5, lambda=0.3; pool = 160 train examples)
  dicl      few-shot, DICLSelector  (PhoBERT + MMR, alpha=0.7, M=50; same 160-example pool)
  random    few-shot, RandomSelector (3 examples drawn from all of std-level train.json); --seed required
  zeroshot  zero-shot, templates/vietnamese_nl2sql.txt
  cot       cot (zero-shot chain-of-thought), templates/cot_vietnamese_nl2sql.txt, no examples (ViPERSQL default)

ViPERSQL is used unchanged (data/ViPERSQL, commit recorded in the meta file). Patched at runtime only, none of
which changes what is selected or what the prompt says:
  * POSMatcher.detect_and_pos_tag is memoised per (text, language) (deterministic CRF tagger; ViR2 only);
  * LLMInterface._initialize_llm returns a recorder, so the prompt captured is exactly what
    `self.llm.invoke(prompt)` would receive (after ViPERSQL's own `Question:` underscore rewrite);
  * RandomSelector.select_examples is wrapped to COUNT silent fallbacks from vir2/dicl to random selection;
  * FewShotStrategy.select_examples is wrapped to record the selected examples;
  * random: ViPERSQL never seeds Python's `random`; here it is seeded per question with (seed, i), so a run
    is reproducible and does not depend on sharding.

Run (CPU, from VIR2/):  ../.venv/bin/python code/build_prompts.py --method dicl --split dev [--limit 10]
                        [--shard K --nshards N]   then   --merge --nshards N
Output:     Ket_Qua/prompts/<run>/prompts_<split>[.shardK].jsonl (+ .meta.json), <run> = method or random_s<seed>
Resumable: ids already in the output file are skipped.
"""
import argparse
import contextlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import OUT, VIPER

LOGD = OUT / "logs"
METHODS = {  # method -> (ViPERSQL strategy, example selection strategy)
    "vir2": ("few-shot", "vir2"), "dicl": ("few-shot", "dicl"), "random": ("few-shot", "random"),
    "zeroshot": ("zero-shot", None), "cot": ("cot", None),
}
N = {"dev": 954, "test": 1908}


class _Msg:
    def __init__(self, content):
        self.content = content


class Recorder:
    def __init__(self):
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return _Msg("")


def run_name(method, seed):
    return f"random_s{seed}" if method == "random" else method


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--split", required=True, choices=list(N))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)  # example ORDER depends on it (float ties); keep 8
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    if (a.method == "random") != (a.seed is not None):
        sys.exit("--seed is required for --method random and only for it")

    run = run_name(a.method, a.seed)
    outd = OUT / "prompts" / run
    outd.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge(outd, a.split, a.nshards)
    tag = "" if a.shard is None else f".shard{a.shard}"
    out_path = outd / f"prompts_{a.split}{a.out_suffix}{tag}.jsonl"
    LOGD.mkdir(parents=True, exist_ok=True)
    log_path = LOGD / f"build_prompts_{run}_{a.split}{a.out_suffix}{tag}.log"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["i"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    os.chdir(VIPER)  # ViPERSQL uses paths relative to its repo root
    sys.path.insert(0, str(VIPER))
    import torch
    torch.set_num_threads(a.threads)
    from mint import ViPERConfig, create_strategy, load_dataset, load_tables_info
    from mint.core import llm_interface
    from mint.selectors import random_selector
    from mint.strategies import few_shot
    from mint.metrics import pos_match

    _orig_tag = pos_match.POSMatcher.detect_and_pos_tag
    _tag_cache = {}

    def _cached_tag(self, text, language=None):
        k = (text, language)
        if k not in _tag_cache:
            _tag_cache[k] = _orig_tag(self, text, language)
        return list(_tag_cache[k])

    pos_match.POSMatcher.detect_and_pos_tag = _cached_tag

    rec = Recorder()
    llm_interface.LLMInterface._initialize_llm = lambda self: rec

    random_calls = {"n": 0}
    _orig_random = random_selector.RandomSelector.select_examples

    def _counted_random(self, *args, **kw):
        random_calls["n"] += 1
        return _orig_random(self, *args, **kw)

    random_selector.RandomSelector.select_examples = _counted_random

    chosen = {"last": None}
    _orig_select = few_shot.FewShotStrategy.select_examples

    def _record_select(self, *args, **kw):
        ex = _orig_select(self, *args, **kw)
        chosen["last"] = [dict(db_id=e.get("db_id"), question=e.get("question"), query=e.get("query")) for e in ex]
        return ex

    few_shot.FewShotStrategy.select_examples = _record_select

    strategy_name, selector = METHODS[a.method]
    with open(log_path, "a", encoding="utf-8") as logf:
        with contextlib.redirect_stdout(logf):
            config = ViPERConfig(strategy=strategy_name, level="std", split=a.split, num_samples=a.limit,
                                 example_selection_strategy=selector or "random", model_name="recorder",
                                 results_dir=str(Path(tempfile.gettempdir()) / "vir2_viper_results"))  # stays empty
            strategy = create_strategy(config.strategy, config)
            dataset = load_dataset(dataset_name="vitext2sql", split=a.split, level="std")
            tables = load_tables_info(dataset_name="vitext2sql", level="std")
    if a.limit:
        dataset = dataset[: a.limit]

    meta = dict(
        vipersql_commit=subprocess.run(["git", "-C", str(VIPER), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        run=run, method=a.method, split=a.split, n=len(dataset), level="std", strategy=strategy_name, selector=selector,
        temperature=config.temperature, max_tokens=config.max_tokens, template=config.template_path,
        torch=torch.__version__, torch_threads=a.threads,
        note="prompt = text passed to ChatOpenAI.invoke(prompt) -> one user message, no system message",
    )
    if strategy_name == "few-shot":
        meta["K"] = config.few_shot_examples
    if a.method == "vir2":
        meta.update(M=config.vir2_candidate_pool_size, B=config.vir2_beam_size, lambda_div=config.vir2_diversity_weight,
                    pos_tag_memoised=True)
    if a.method == "dicl":
        meta.update(alpha=strategy._selector.alpha, M=strategy._selector.M, pool="std-level/dicl_candidates.json")
    if a.method == "random":
        meta.update(seed=a.seed, pool="std-level/train.json", seeding="random.seed(seed * 1_000_000 + i) per question")
    if a.method == "cot":
        meta.update(cot_include_examples=config.cot_include_examples)
    json.dump(meta, open(outd / f"prompts_{a.split}{a.out_suffix}.meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("meta:", json.dumps(meta, ensure_ascii=False))

    t0, n_new, n_fb = time.time(), 0, 0
    with open(out_path, "a", encoding="utf-8") as f, open(log_path, "a", encoding="utf-8") as logf:
        for i, item in enumerate(dataset):
            if i in done or (a.shard is not None and i % a.nshards != a.shard):
                continue
            if a.method == "random":
                random.seed(a.seed * 1_000_000 + i)
            before_rand, before_n = random_calls["n"], len(rec.prompts)
            chosen["last"] = None
            with contextlib.redirect_stdout(logf):
                strategy.generate_sql(item["question"], tables.get(item["db_id"], {}), item["db_id"])
            if len(rec.prompts) != before_n + 1:
                sys.exit(f"[{i}] expected exactly one prompt, got {len(rec.prompts) - before_n}; see {log_path}")
            fb = selector in ("vir2", "dicl") and random_calls["n"] > before_rand
            n_fb += fb
            if strategy_name == "few-shot" and not chosen["last"]:
                sys.exit(f"[{i}] no examples selected; see {log_path}")
            f.write(json.dumps(dict(i=i, db_id=item["db_id"], question=item["question"], prompt=rec.prompts[-1],
                                    examples=chosen["last"], fallback_random=fb), ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            if n_new % 100 == 0 or fb:
                el = time.time() - t0
                print(f"[{run} {a.split}] {i + 1}/{len(dataset)}  {el / n_new:.2f}s/q  fallbacks={n_fb}", flush=True)
    print(f"done {run} {a.split}: +{n_new} prompts in {time.time() - t0:.0f}s, fallbacks to random = {n_fb}")
    if n_fb:
        sys.exit("fell back to random selection: inspect the log before using these prompts")


def merge(outd, split, nshards):
    n = N[split]
    recs = {}
    for k in range(nshards):
        for line in (outd / f"prompts_{split}.shard{k}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["i"]] = r
    missing = [i for i in range(n) if i not in recs]
    if missing:
        sys.exit(f"{len(missing)} prompts missing, first {missing[:10]}")
    fb = sum(r["fallback_random"] for r in recs.values())
    with open(outd / f"prompts_{split}.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps(recs[i], ensure_ascii=False) + "\n")
    for k in range(nshards):
        (outd / f"prompts_{split}.shard{k}.jsonl").unlink()
    print(f"merged {n} prompts for {outd.name} {split}; fallbacks to random: {fb}")
    if fb:
        sys.exit("fallbacks present")


if __name__ == "__main__":
    main()
