# ViEdge-SQL

Experiment code for **ViEdge-SQL**, a training-free Text-to-SQL pipeline for Vietnamese that runs a local 9B model (Qwen3.5-9B). The pipeline has four stages: pre-processing (adaptive M-Schema, value retrieval), generation (7 branches), execution-guided self-refine, and weighted voting. This repo also holds every baseline, scorer and benchmark port used in the paper.

The repo contains code only. No dataset, database, prompt, prediction or API key is included (see [Data](#data)).

## Layout

| Path | Contents |
|---|---|
| `src/` | The ViEdge-SQL pipeline: M-Schema pre-processing, value retrieval, multi-branch generator, self-refine, selector, SQL post-processing, vLLM pool client, and the team EX/EM scorer (`src/evaluator.py`). The BIRD switches (`set_sql_normalize_mode("bird")`, quoted identifiers, column descriptions, `[Evidence]` block, execution timeout) are off by default, so the defaults reproduce the ViText2SQL / MultiSpider-VI runs. |
| `scripts/` | Drivers. ViText2SQL / MultiSpider-VI: `build_vi_sqlite.py`, `run_benchmark.py` (DAIL-SQL ablation M0–M5), `run_mschema_benchmark.py`, `run_self_refine.py`, `run_multi_generator_v2.py` (full pipeline, Maj@7), `run_selector.py`, `run_slot7_ablation.py`, `eval_final_maj7.py`. English benchmarks: `prepare_bird.py` / `run_bird.py` / `eval_bird.py` (BIRD dev), `prepare_spider.py` / `run_spider.py` / `score_spider.py` (Spider dev), `build_zeroshot_prompts.py` / `score_zeroshot.py` (zero-shot row). |
| `baselines/` | ViText2SQL baselines and scorers: Vietnamese SQLite build + gold verification (`build_vi_db.py`, `verify_vi_db.py`), EX/EM scorers (`eval_ex.py`, `eval_em.py`, `eval_ex_en.py`, `eval_ex_multispider.py`), the wrapper that scores every Table 1 row with the team scorer (`eval_ex_phong.py`, `table1_phong.py`), ViR² / zero-shot / few-shot / CoT / self-consistency prompts (`build_prompts.py`, `vote_sc.py`), OmniSQL, MAC-SQL and CHESS adapters (`omnisql/`, `macsql/`, `chess/` with patches), and the noise study (`noise_vi.py`, `noise_calib.py`, `shift_table.py`). |
| `kaggle/` | Kaggle kernels (2× T4, vLLM, Qwen3.5-9B fp16 TP=2) for the BIRD, Spider and zero-shot runs, with push and watch scripts. |
| `kaggle_run/` | Kaggle serving kernels and notebooks used for the ViText2SQL / MultiSpider-VI runs (outputs stripped). `endpoints.example.json` shows the endpoint file format. |
| `notebooks/` | vLLM serving notebooks for Qwen3.5-27B (scaling runs), outputs stripped. |
| `docs/BENCHMARK_RESULTS_phong.md` | Run log of the pipeline development (ablations, per-mode scores). |

## Where the paper numbers come from

| Result | Produced by | Scored by |
|---|---|---|
| Table 1: ViEdge-SQL on ViText2SQL dev/test | `scripts/run_multi_generator_v2.py --data-dir data/processed` | `src/evaluator.py` (954 / 1,908 questions) |
| Table 1: baselines | `baselines/` (prompts → Kaggle → SQL) | `baselines/eval_ex_phong.py` → `baselines/table1_phong.py` (the same team scorer, after renaming identifiers to the team database build) |
| Table 2: MultiSpider-VI dev, Spider dev (English) | `scripts/run_multi_generator_v2.py --data-dir data/multispider_vi`; `scripts/run_spider.py` | `baselines/eval_ex_multispider.py` (test-suite `result_eq`) |
| Table 3: BIRD dev | `scripts/run_bird.py` | `scripts/eval_bird.py` (official BIRD rule, 30 s) |
| Table 3: Qwen3.5-9B zero-shot, our prompt | `scripts/build_zeroshot_prompts.py` → `kaggle/zeroshot_kernel/run.py` | `scripts/score_zeroshot.py` |
| Table 4: ablation | `scripts/run_benchmark.py`, `run_mschema_benchmark.py`, `run_self_refine.py`, `run_multi_generator_v2.py` | `src/evaluator.py` |

## Data

Nothing below is redistributed; download each from its source:

- ViText2SQL (VinAI Research, [github.com/VinAIResearch/ViText2SQL](https://github.com/VinAIResearch/ViText2SQL)). Its license does not allow redistributing the data or modified versions, so the Vietnamese databases are rebuilt locally with `scripts/build_vi_sqlite.py` (Spider SQLite files with ViText2SQL's Vietnamese table/column names; cell values unchanged).
- Spider 1.0, BIRD dev, MultiSpider-VI.
- Third-party code: `git clone https://github.com/taoyds/spider third_party/spider` (used by `src/evaluator.py`), and [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval) for `baselines/`.

Expected places: the team pipeline reads `data/{processed,multispider_vi,spider_raw}` inside the repo; `baselines/common.py` reads `../data/{ViText2SQL,spider_data,test-suite-sql-eval,...}` next to the repo and writes results to `Ket_Qua/`. Shell, sbatch and Kaggle scripts keep the absolute paths of the machines they ran on; edit them before reuse.

## Secrets

API keys and endpoints are read from files that are not in the repo (`.env`, `kaggle_run/endpoints.json`, Kaggle credentials). Never commit them; `.gitignore` excludes them.

## Authors

Pipeline (`src/`, ViText2SQL / MultiSpider-VI scripts, serving notebooks): Phong. Baselines, scorers, noise study, BIRD / Spider ports and zero-shot runs (`baselines/`, `kaggle/`, BIRD / Spider scripts): Kiệt.
