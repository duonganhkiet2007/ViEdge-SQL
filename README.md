<div align="center">

# ViEdge-SQL


<p>
<img alt="Model: Qwen3.5-9B" src="https://img.shields.io/badge/Model-Qwen3.5--9B-6a4ce2?style=flat-square">
<img alt="Training-free: no weight updates" src="https://img.shields.io/badge/Training--free-no%20weight%20updates-008a17?style=flat-square">
<img alt="Python: 3.11" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white">
<img alt="vLLM: 0.17.0" src="https://img.shields.io/badge/vLLM-0.17.0-5f666d?style=flat-square">
</p>

[**Pipeline**](#pipeline) &nbsp;•&nbsp; [**Results**](#results) &nbsp;•&nbsp; [**Repository layout**](#repository-layout) &nbsp;•&nbsp; [**How to run**](#how-to-run)

</div>

ViEdge-SQL turns Vietnamese questions into SQL with a local 9B model on one consumer GPU, and no model weights are updated anywhere. Its four-stage core combines LLM-free pre-processing, seven candidates from three reasoning strategies, execution-guided repair, and weighted voting. For messy enterprise data (Zalo AI DataMate) it adds a database organizer and a few rule-based components.

<div align="center">

| ViText2SQL test | MultiSpider-VI dev | Spider dev | BIRD dev | DataMate public / private |
|:---:|:---:|:---:|:---:|:---:|
| **87.42** | **82.11** | **87.81** | **66.62** | **66.30 / 36.60** |

<p><sub>Execution accuracy (EX, %). DataMate reports answer accuracy with the enterprise extension.</sub></p>

</div>

This repository holds the code of the core pipeline and of the benchmark experiments. It contains no dataset, database, prompt, prediction or API key.

## Pipeline

![ViEdge-SQL pipeline: pre-processing, candidate generation and self-refinement, weighted voting](docs/figures/pipeline.png)

The database organizer on the left is used for DataMate only.

**Stage 1: Pre-processing, without any LLM call**
- *Value grounding* finds database values mentioned in the question. It combines BGE-M3 similarity with BM25 on accented and unaccented text, so a question typed without diacritics can still match. Simple rules also turn amounts ("triệu", "tỷ") and phrases such as "ít nhất" into hints.
- *Schema linking and Adaptive M-Schema* rank the columns. Schemas under 90 columns keep every column and only mark the relevant ones; larger schemas are pruned, and foreign-key paths are kept.
- *Masked few-shot* retrieves the three most similar training questions after masking names and values. Examples never come from a dev or test set, nor from the database being queried. Each benchmark uses its own training split; BIRD uses the Spider training questions.

**Stage 2: Seven candidates in one wave**

| Strategy | Candidates | Temperature | Thinking | Voting weight |
|---|:---:|---|:---:|:---:|
| Divide-and-Conquer CoT (DC) | 3 | 0.0, 0.6, 0.6 | on | 1.0 |
| Query-plan CoT (QP) | 2 | 0.0, 0.6 | on | 1.0 |
| Program-of-Thought (PoT), Pandas sketch → SQL | 2 | 0.2, 0.6 | off | 0.5 |

**Stage 3: Execution-guided self-refine.** Every candidate is executed. A query that fails gets up to two repair rounds with the database error message. A query that returns nothing, or only NULLs, gets one round with the nearest values that exist in the database; that repair is kept only if it returns rows and leaves the query structure unchanged.

**Stage 4: Weighted execution voting.** Candidates with the same result form a cluster, scored by the sum of their weights, minus 0.25 if every member had to be repaired. Non-empty clusters rank first, and ties favour a greedy candidate. No extra LLM call is needed.

### Enterprise extension (DataMate)

DataMate shops are folders of Excel, CSV and SQLite files plus a README of business rules. Tables are scattered, no keys or joins are declared, numbers and dates use Vietnamese formats, and questions are informal. The extension adds no trained component.

**Database organizer.** Two offline steps turn each shop into one DuckDB database:
- *ETL* finds the real header by scoring the top rows; removes banners, repeated headers and summary or total rows; parses Vietnamese currency and date strings into typed columns; and merges period-split sheets, detected by their names or by high column-name overlap.
- *Enricher* adds derived columns (normalized status, line amounts), builds one-row-per-order views for multi-item tables so that orders are not counted twice, and infers join keys from the overlap of distinct values between tables.

![Database organizer on a toy pharmacy shop: raw monthly sheets before, one typed DuckDB table and an order view after](docs/figures/organizer_example.png)

**Auxiliary components.**
1. README and rulebook lines are added to the prompt.
2. A rule-based resolver turns relative dates ("last month") into absolute ranges.
3. Semantic guards add a third repair trigger for queries that run but are likely wrong, such as counting rows instead of orders.
4. The voting selector gives a small tie-breaking bonus to queries that use the organizer's normalized sources, and formats the answer by its voted type.

These hand-written rules were developed on the DataMate public set.

> The enterprise extension is not in this repository yet. The paper plans to release it alongside the core code.

## Results

All numbers are in % (EX, or answer accuracy on DataMate). Each configuration was run once. Bold marks the best score in a column.

### ViText2SQL (954 dev / 1,908 test questions)

| Method | Dev | Test |
|---|---:|---:|
| Zero-shot (Qwen3.5-9B) | 61.95 | 64.47 |
| ViR² (Qwen3.5-9B) | 66.77 | 64.88 |
| CoT + Maj@7 (Qwen3.5-9B) | 68.45 | 72.48 |
| MAC-SQL (Qwen3.5-9B) | 66.46 | 74.16 |
| OmniSQL-7B (fine-tuned) | 72.12 | 72.06 |
| DAIL-SQL 5-shot (Qwen3.5-9B) | 75.79 | 76.73 |
| DAIL-SQL + Gemini 3.1 Flash Lite (API) | **88.05** | 86.90 |
| **ViEdge-SQL (Qwen3.5-9B)** | 85.85 | **87.42** |

ViEdge-SQL gains 23.9 (dev) and 23.0 (test) points over zero-shot and beats the best open-weight baseline, DAIL-SQL 5-shot with the same 9B model, by 10.06 (dev) and 10.69 (test) points. Its test score is the highest in the table, 0.52 above the Gemini API system, which leads on dev by 2.20. Its predictions execute without error on 100.00% of dev and 99.95% of test.

- **Gemini row:** our Vietnamese adaptation of DAIL-SQL, with value retrieval and draft SQL from Qwen3-4B.
- **CoT + Maj@7:** 86 questions (2 dev, 84 test) timed out and count as wrong, so this baseline is underestimated. If all 84 were correct, its test score would be 76.88.

### MultiSpider-VI and Spider dev (1,034 parallel questions)

| Method | Deployment | EX |
|---|---|---:|
| DeepSeek-R1-Distill-Qwen-32B | open, 32B | 76.69 |
| Qwen2.5-Coder-7B + QLoRA | fine-tuned, 7B | 79.9 |
| COLA + DeepSeek-R1-Distill-Llama-70B | open, 70B | 82.04 |
| COLA + OpenAI-o1-1217 | API | 82.15 |
| DAIL-SQL + GPT-4o | API | **82.37** |
| **ViEdge-SQL**, MultiSpider-VI dev | open, 9B | 82.11 |
| ViEdge-SQL, the same questions in English (Spider dev) | open, 9B | 87.81 |

Baseline numbers are taken from the cited papers.

ViEdge-SQL beats the 32B open baseline by 5.42 points, matches the 70B COLA system, and is 0.26 points (about 3 questions) behind DAIL-SQL + GPT-4o. The English–Vietnamese gap is 5.70 points (87.81 vs. 82.11), close to the 5.4-point drop reported for fine-tuned 7B models.

The two ViEdge-SQL rows use different scorers (see [Scorers](#scorers)). With one scorer for both languages, the gap is 5.80 points with `src/evaluator.py` (87.91 vs. 82.11) and 5.60 points with the test-suite comparison (87.81 vs. 82.21).

### English benchmarks (dev sets, models up to 15B)

| System | Type | Candidates | BIRD | Spider |
|---|---|:---:|---:|---:|
| Qwen3.5-9B, greedy / Maj@8 | TF | 1 / 8 | 51.90 / 58.91 | – |
| Alpha-SQL-7B / 14B | TF | 24 | 66.80 / 68.70 | 84.0 / 87.0 |
| OmniSQL-7B, greedy / Maj@8 | SFT | 1 / 8 | 63.90 / 66.10 | – |
| SQL-R1-7B, SC@8 | SFT+RL | 8 | 66.60 | 87.6 |
| CSC-SQL-7B | RL | 64 | 69.19 | – |
| Arctic-R1-14B | SFT+RL | 1 | **70.10** | – |
| Qwen3.5-9B, zero-shot, our prompt | TF | 1 | 57.11 | 80.27 |
| **ViEdge-SQL (Qwen3.5-9B)** | TF | 7 + repairs | 66.62 | **87.81** |

TF: training-free. SFT / RL: supervised / reinforcement fine-tuning. Our BIRD runs add the evidence text, BIRD's column descriptions, quoted identifiers, a 30 s execution timeout and their own SQL clean-up; everything else is as on the other benchmarks. Except for the last two rows, numbers come from the cited papers, and Spider scores there may use the test-suite variant of EX, so treat the comparison as approximate.

### Ablation on ViText2SQL

Each row adds one component to the row above.

| Configuration | Dev | Δ | Test | Δ |
|---|---:|---:|---:|---:|
| DAIL-SQL 5-shot + value retrieval | 75.79 | | 76.73 | |
| + Adaptive M-Schema | 77.04 | +1.25 | 75.26 | −1.47 |
| + Strict system prompt | 78.41 | +1.37 | 76.00 | +0.74 |
| + Execution-guided self-refine | 82.70 | +4.29 | 85.12 | +9.12 |
| + 7 branches, naive vote | 85.22 | +2.52 | 87.11 | +1.99 |
| + Weighted voting | **85.85** | +0.63 | **87.42** | +0.31 |

The 85.12 on test is the refined greedy DC branch of the full run (3-shot, thinking on), so that step also includes the change of prompt strategy. Within that branch, self-refine alone raises test EX from 81.50 to 85.12 (+3.62). On dev, 82.70 comes from adding self-refine alone to the row above.

### How many candidates are needed?

<img src="docs/figures/candidates.png" width="620" alt="EX and Oracle@N against the number of candidates N on ViText2SQL dev, ViText2SQL test and MultiSpider-VI dev">

Labels under N give the completion-token cost relative to one candidate. Oracle@N is the share of questions where at least one of the N candidates is correct.

| | ViText2SQL dev | ViText2SQL test | MultiSpider-VI dev |
|---|---:|---:|---:|
| EX, N = 1 (one greedy DC) | 82.70 | 85.12 | 79.59 |
| EX, N = 3 (1 DC + 1 QP + 1 PoT) | 84.38 | 86.74 | 81.33 |
| EX, N = 5 (3 DC + 2 QP) | 85.43 | 87.42 | 81.53 |
| EX, N = 7 (full) | 85.85 | 87.42 | 82.11 |
| Oracle@7 | 91.72 | 92.14 | 89.07 |

Going from one to seven candidates adds 2.30–3.15 points on all three sets (exact McNemar test, p < 0.001), while completion tokens grow from about 580 to about 3,740 per question. The two Program-of-Thought branches (N = 5 → 7) run without thinking, so they add only 7.3–9.8% completion tokens; they raise Oracle@N by 1.00–2.10 points, but their EX gain alone is not significant (p ≥ 0.18).

### Zalo AI DataMate

The public test has 1,000 questions over 14 shops. The private test has 500 questions over 17 other, unseen shops. We report answer accuracy.

| Configuration | Organizer | Public | Private |
|---|:---:|---:|---:|
| Base | × | 10.60 | 13.60 |
| **ViEdge-SQL** (Base + organizer) | ✓ | **66.30** | **36.60** |

*Base* is the core pipeline with the auxiliary components, but each raw sheet, CSV and SQLite table is loaded as-is into DuckDB. The organizer accounts for almost all of the gain (+55.70 public, +23.00 private). Without it, raw files fail in three ways:

- **Too many tables.** Unmerged sheets give up to 62 tables per shop (163 public and 284 private in total), so prompts grow long and SQL is cut off or invalid. The organizer consolidates them into 72 public and 82 private typed tables, with order-level views and inferred joins.
- **One month instead of all.** 46.9% (public) and 58.2% (private) of the selected queries read only one period-split sheet.
- **No names, no types.** 49.0% (public) and 74.2% (private) of the columns have no meaningful name, and about 85% stay plain text with no date column, so queries rely on fragile string casts that often return nothing.

As a result, only 17.7% (public) and 19.7% (private) of the candidates run and return rows, against 86.6% and 69.3% with the organizer.

**Where the errors are.** Each of the 654 errors (337 public, 317 private, all 31 shops) gets one root cause, checked in this order:

| Share of all questions (%) | Public | Private |
|---|---:|---:|
| **Correct (accuracy)** | **66.3** | **36.6** |
| Selection: a candidate was right but lost the vote | 8.4 | 9.0 |
| Data: file cleaning or organizer error | 5.9 | 14.0 |
| Knowledge: business rule or term missed | 5.8 | 15.0 |
| Reasoning: wrong SQL | 13.6 | 25.4 |
| Oracle@7 | 74.7 | 45.6 |

Labels come from an LLM-assisted procedure. A second, blind LLM annotator checked 60 of them (κ = 0.64, or 0.49 without Selection); no human annotation was involved.

- From public to private, accuracy falls by 29.7 points and Oracle@7 by 29.1, while voting losses stay similar (8.4 vs. 9.0). Most of the gap comes from questions where none of the seven candidates is correct.
- Data and Knowledge errors grow the most, from 11.7% to 29.0% of all questions, followed by Reasoning (13.6% to 25.4%).
- Five causes explain 105 of the 317 private errors: unmapped cancellation slang, unfilled merged cells, a dropped sheet header, duplicate rows and a duplicated bank file. Per-shop private accuracy ranges from 10% to 100%.
- The hand-written rules were developed on the public set, so the public score is optimistic. The private score is the fairer estimate for unseen shops. No fix was derived from the private analysis.

### Limitations

- One backbone (Qwen3.5-9B) and one run per configuration.
- Seven generation calls per question, plus up to two repair rounds for each failing branch (0.25–0.49 branches refined per question). The paper reports about 20 s per question on one RTX 3090 Ti: slower than greedy decoding, but local and training-free.
- MultiSpider-VI shares source questions with ViText2SQL, whose dev set was used for the design choices.
- On DataMate, the enterprise rules are hand-written and only the database organizer is ablated, not each auxiliary component. Unseen shops remain hard: 36.60% on the private test.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | The core pipeline: M-Schema pre-processing, value retrieval, seven-branch generator, self-refine, voting, vLLM client, and the EX/EM scorer (`evaluator.py`). BIRD-specific switches are off by default. |
| `scripts/` | Drivers for data preparation, the full pipeline, the ablations, and the BIRD, Spider and zero-shot runs. |
| `baselines/` | ViText2SQL baselines (zero-shot, ViR², CoT + Maj@7, OmniSQL, MAC-SQL, and a CHESS port), their scorers, and a question-noise study. |
| `kaggle/`, `kaggle_run/`, `notebooks/` | Kaggle kernels and vLLM serving notebooks, outputs stripped. |
| `docs/` | Figures and the development log (`BENCHMARK_RESULTS_phong.md`). |

## How to run

### 1. Install

We used Python 3.11. Keep vLLM in its own environment.

```bash
git clone https://github.com/duonganhkiet2007/ViEdge-SQL.git
cd ViEdge-SQL
git clone https://github.com/taoyds/spider third_party/spider      # used by src/evaluator.py

pip install torch sentence-transformers rank-bm25 sqlglot nltk numpy scipy   # pipeline environment
pip install vllm==0.17.0                                                     # serving environment
```

### 2. Get the data

Download each dataset from its source and follow its license. ViText2SQL does not allow redistribution of the data or of modified versions, so its Vietnamese databases are rebuilt on your machine.

| Dataset | Place it in |
|---|---|
| [ViText2SQL](https://github.com/VinAIResearch/ViText2SQL) | `data/ViText2SQL/` |
| [Spider 1.0](https://yale-lily.github.io/spider) (`tables.json`, `database/`) | `data/spider_raw/data/` |
| MultiSpider-VI (`train.json`, `dev.json`, `tables.json`, and Spider's `database/`) | `data/multispider_vi/` |
| [BIRD dev](https://bird-bench.github.io/) | anywhere, passed with `--db-dir` |

Then build the Vietnamese databases and the processed splits in `data/processed/`:

```bash
python scripts/build_vi_sqlite.py
```

For MultiSpider-VI, `tables.json` also needs three extra fields that the pipeline reads: `table_names_raw_vi`, `column_names_raw_vi` (Vietnamese natural names) and `column_names_en` (original names).

### 3. Serve the model

```bash
vllm serve Qwen/Qwen3.5-9B --served-model-name qwen3.5-9b \
  --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 --enable-prefix-caching --seed 2026 --port 8000
```

On Kaggle 2×T4, use `--dtype half --tensor-parallel-size 2 --max-num-seqs 48` instead.

The paper used one RTX 3090 Ti (24 GB) for ViText2SQL and MultiSpider-VI, and Kaggle 2×T4 (tensor parallel 2) for BIRD, Spider and the open baselines.

List one or more servers in `kaggle_run/endpoints.json` (ignored by git):

```json
[{"name": "local", "url": "http://127.0.0.1:8000", "key": "EMPTY", "model": "qwen3.5-9b"}]
```

### 4. Run ViEdge-SQL on the Vietnamese benchmarks

```bash
# ViText2SQL. Use --split test for the test set; add --limit 10 for a quick check.
python scripts/run_multi_generator_v2.py --split dev --embed-device cuda \
  --out-tag viedge_vitext2sql --jsonl-name viedge_vitext2sql_dev.jsonl

# MultiSpider-VI
python scripts/run_multi_generator_v2.py --data-dir data/multispider_vi --split dev --embed-device cuda \
  --out-tag viedge_multispider --jsonl-name generator_v2_pot2_multispider_dev_candidates.jsonl

# Vote and score again from saved candidates, without any LLM call
python scripts/eval_final_maj7.py --split dev --out-tag viedge_vitext2sql \
  --jsonl outputs/viedge_vitext2sql_dev.jsonl
```

Candidates go to `outputs/`, predictions and scores to `results/<out-tag>/`. The first run builds the search indices. An interrupted run continues where it stopped. Use `--embed-device cpu` if vLLM already fills the GPU.

### 5. Run on Spider and BIRD

Both runners work in two phases: build the indices (on GPU, before serving the model), then generate. The preparation scripts read their source folders from constants at the top of the file (`DATA` in `prepare_spider.py`; `BIRD_DIR` and `VIPER_DIR` in `prepare_bird.py`); set these first.

```bash
# Spider dev (English)
python scripts/prepare_spider.py
python scripts/run_spider.py --db-dir <spider>/database --build-only --embed-device cuda --emb-cache spider_emb.pkl
python scripts/run_spider.py --db-dir <spider>/database --emb-cache spider_emb.pkl --endpoints kaggle_run/endpoints.json
python scripts/score_spider.py --en outputs/cands_spider_dev_*.jsonl   # also rescores the MultiSpider-VI run of step 4

# BIRD dev
python scripts/prepare_bird.py --out data
python scripts/run_bird.py --sets dev_en --db-dir <bird>/dev_databases --build-only --embed-device cuda --emb-cache bird_emb.pkl
python scripts/run_bird.py --sets dev_en --db-dir <bird>/dev_databases --emb-cache bird_emb.pkl --endpoints kaggle_run/endpoints.json
python scripts/eval_bird.py --set dev_en --db-dir <bird>/dev_databases --cands outputs/cands_dev_en*.jsonl
```

### 6. Reproduce the ablation and the baselines

| Result | Command or script |
|---|---|
| DAIL-SQL 5-shot + value retrieval | `scripts/run_benchmark.py --backend vllm --vllm-url http://127.0.0.1:8000 --model qwen3.5-9b --modes M4_dail_qmask_5shot --out-tag dail_5shot` |
| + Adaptive M-Schema | `scripts/run_mschema_benchmark.py --vllm-url http://127.0.0.1:8000 --index-subdir bge_m3_indices_v3 --v3-mode --modes P2_mschema_qmask_5shot --out-tag mschema` |
| + Strict system prompt | the same command with `--strict-sys-prompt --out-tag strict` |
| + Self-refine | dev: `scripts/run_self_refine.py --vllm-url http://127.0.0.1:8000`; test: `dc_greedy` branch in the results of step 4 |
| + 7 branches, weighted voting | step 4 |
| Gemini baseline | `scripts/run_benchmark.py --backend gemini`, with the API keys in `.env` |
| Zero-shot on Spider and BIRD | `scripts/build_zeroshot_prompts.py` → `kaggle/zeroshot_kernel/run.py` → `scripts/score_zeroshot.py` |
| Other ViText2SQL baselines | `baselines/` writes the SQL files; `baselines/eval_ex_phong.py` scores them with the same scorer as ViEdge-SQL; `baselines/table1_phong.py` builds the table |

#### Scorers

ViText2SQL and MultiSpider-VI use `src/evaluator.py`. Spider uses `baselines/eval_ex_multispider.py`, which relies on [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval). BIRD uses `scripts/eval_bird.py`, which follows the official rule with a 30 s timeout.

#### Paths to adapt

- `baselines/` and the Spider scorer read a `data/` folder *next to* the repository: `../data/spider_data`, `../data/ViText2SQL`, `../data/test-suite-sql-eval`.
- Shell scripts in `baselines/` call that folder by its old name `code/`. Run `ln -s baselines code` before using them.
- The `.sh` and `.sbatch` files and the Kaggle push scripts still contain absolute paths of our machines.
