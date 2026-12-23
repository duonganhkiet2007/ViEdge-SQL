<div align="center">

# ViEdge-SQL

<h3>Training-Free Vietnamese Text-to-SQL<br>with Compact Local Language Models</h3>

<p>
<img alt="Model: Qwen3.5-9B" src="https://img.shields.io/badge/Model-Qwen3.5--9B-6a4ce2?style=flat-square">
<img alt="Training-free: no weight updates" src="https://img.shields.io/badge/Training--free-no%20weight%20updates-008a17?style=flat-square">
<img alt="Python: 3.11" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white">
<img alt="vLLM: 0.17.0" src="https://img.shields.io/badge/vLLM-0.17.0-5f666d?style=flat-square">
</p>

[**Pipeline**](#pipeline) &nbsp;•&nbsp; [**Results**](#results) &nbsp;•&nbsp; [**Repository layout**](#repository-layout) &nbsp;•&nbsp; [**How to run**](#how-to-run)

</div>

ViEdge-SQL is a training-free Text-to-SQL framework for small local language models: no model is updated, and Qwen3.5-9B and BGE-M3 are used off the shelf. It has four stages: LLM-free pre-processing, multi-strategy generation, execution-guided self-refinement, and weighted voting. For the Zalo AI DataMate benchmark (messy spreadsheets, informal questions, implicit business rules) it adds a database organizer and four auxiliary components.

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

**Stage 1: Pre-processing, without any LLM call.** It builds a compact prompt context with only the schema elements, cell values and demonstrations relevant to the question.
- *Two-channel value grounding* matches mentions in the question to cell values. The dense channel embeds raw cell values with BGE-M3 (cosine ≥ 0.48). The lexical channel runs BM25 on accented and unaccented text and reranks with normalized longest common subsequence (unaccented scores × 0.94, LCS ≥ 0.78). At most 3 values per column and 12 hits are kept.
- *Schema linking and Adaptive M-Schema.* Each column is embedded from its table and column names and sample values; the top-K columns (K = 15, or 28 for large schemas) plus the value-grounded columns form S_ret. Below 90 columns, soft selection keeps every table, column, type and key, and adds descriptions and sample values for S_ret. From 90 columns up, hard pruning keeps S_ret plus the tables that link them through foreign keys.
- *One-pass masked few-shot.* Numbers and quoted strings become `<unk>`, and words matching table or column names become `<mask>`. The three nearest masked training questions (BGE-M3) are used as demonstrations, with no draft SQL. Pools exclude the target database, so no dev or test example is retrieved.

**Stage 2: Seven candidates in one parallel round**

| Strategy | Candidates | Temperature | Thinking | Voting weight |
|---|:---:|---|:---:|:---:|
| Divide-and-Conquer CoT (DC) | 3 | 0.0, 0.6, 0.6 | on | 1.0 |
| Query-plan CoT (QP) | 2 | 0.0, 0.6 | on | 1.0 |
| Program-of-Thought (PoT), Pandas sketch → SQL | 2 | 0.2, 0.6 | off | 0.5 |

All seven candidates share the Stage 1 prefix, so it is prefilled once. The SQL strategies think with a 1,536-token cap; Program-of-Thought does not think (768-token cap), and its Pandas code is never executed.

**Stage 3: Execution-guided self-refine.** Every candidate is executed read-only. A hard error (syntax error, unknown table or column, timeout) gets up to two repair rounds with the database error message. A soft error (zero rows or only NULLs) gets one round with the top-5 nearest database values for each filter literal.

**Stage 4: Weighted execution voting.** Candidates that still fail are dropped. The rest are grouped by identical results, compared by values only. A cluster scores the sum of its weights, minus 0.25 if every member was repaired. Non-empty clusters rank first, and ties favour a greedy candidate. The winner is a query that needed no repair, otherwise the shortest one; if all candidates fail, the greedy Divide-and-Conquer candidate is returned. The weights were set by hand from each strategy's EX on ViText2SQL dev and are fixed for all benchmarks.

### Enterprise extension (DataMate)

DataMate shops are folders of Excel, CSV and SQLite files plus a README of business rules. Tables are scattered, no keys or joins are declared, numbers and dates use Vietnamese formats, and questions are informal. The extension adds no trained component.

**Database organizer.** Two offline steps turn each shop into one DuckDB database:
- *ETL* finds the real header by scoring the top rows; removes banners, repeated headers and summary or total rows; parses Vietnamese currency and date strings into typed columns; and merges period-split sheets, detected by their names or by high column-name overlap.
- *Enricher* adds derived columns (normalized status, line amounts), builds one-row-per-order views for multi-item tables so that orders are not counted twice, and infers join keys from the overlap of distinct values between tables.

![Database organizer on a toy pharmacy shop: raw monthly sheets before, one typed DuckDB table and an order view after](docs/figures/organizer_example.png)

**Auxiliary components.**
1. Lines from the shop's README and a hand-written rulebook are added to the prompt.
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

ViEdge-SQL gains 23.9 (dev) and 23.0 (test) points over zero-shot and beats the best open-weight baseline, DAIL-SQL 5-shot with the same 9B model, by over 10 points. Its test score is the best in the table (+0.52 over the Gemini API, though −2.20 on dev). ValidSQL (share of executable queries) is 100.00% on dev and 99.95% on test.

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

TF: training-free. SFT / RL: supervised / reinforcement fine-tuning. ViEdge-SQL reaches 66.62% on BIRD dev (+9.51 over our zero-shot run), matching Alpha-SQL-7B and SQL-R1-7B, and 87.81% on Spider dev (+7.54 over zero-shot). Except for the last two rows, numbers come from the cited papers, and some Spider scores there use the test-suite variant of EX, so the comparison is approximate.

### Ablation on ViText2SQL

Each row adds one component to the row above, so each gain depends on the order of addition. One exception: on test, the self-refinement row also switches to the 3-shot greedy DC prompt with thinking on, so self-refinement alone accounts for +3.62 of the +9.12 (see [Implementation notes](#implementation-notes)). The base includes value retrieval. Naive vote: equal weights, no soft-empty filtering.

| Configuration | Dev | Δ | Test | Δ |
|---|---:|---:|---:|---:|
| DAIL-SQL 5-shot | 75.79 | | 76.73 | |
| + Adaptive M-Schema | 77.04 | +1.25 | 75.26 | −1.47 |
| + Strict system prompt | 78.41 | +1.37 | 76.00 | +0.74 |
| + Execution-guided self-refinement | 82.70 | +4.29 | 85.12 | +9.12 |
| + 7 candidates, naive vote | 85.22 | +2.52 | 87.11 | +1.99 |
| + Weighted voting | **85.85** | +0.63 | **87.42** | +0.31 |

Execution-guided self-refinement gives the largest gain. Seven candidates with naive voting add +2.52 (dev) and +1.99 (test), whereas weighting adds only +0.63 and +0.31, so most of the benefit comes from the candidate pool itself.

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

Going from one to seven candidates adds 2.30–3.15 points on all three sets (exact McNemar test, p < 0.001), while completion tokens grow from about 580 to about 3,740 per question. The two Program-of-Thought candidates (N = 5 → 7) run without thinking, so they add only 7.3–9.8% completion tokens; they raise Oracle@N by 1.00–2.10 points, but their EX gain alone is not significant (p ≥ 0.18).

### Zalo AI DataMate

The public test has 1,000 questions over 14 shops. The private test has 500 questions over 17 other, unseen shops. We report answer accuracy.

| Configuration | Organizer | Public | Private |
|---|:---:|---:|---:|
| Base | × | 10.60 | 13.60 |
| **ViEdge-SQL** (Base + organizer) | ✓ | **66.30** | **36.60** |

*Base* is the core pipeline with the auxiliary components but without the organizer: raw sheets, CSVs and SQLite tables are loaded as-is into DuckDB. The organizer accounts for virtually all of the gain (+55.70 public, +23.00 private). Without it, raw files fail in three ways:

- **Too many tables.** Unmerged sheets give up to 62 tables per shop (163 public and 284 private in total), so prompts grow long and SQL is cut off or invalid. The organizer consolidates them into 72 public and 82 private typed tables, with order-level views and inferred joins.
- **One month instead of all.** 46.9% (public) and 58.2% (private) of the final queries read only one period's sheet (e.g., one month).
- **No names, no types.** 49.0% (public) and 74.2% (private) of the columns have no meaningful name, and about 85% stay plain text with no date column, so queries rely on fragile string casts that often return nothing.

As a result, only 17.7% (public) and 19.7% (private) of the candidates run and return rows, against 86.6% and 69.3% with the organizer.

**Where the errors are.** Each of the 654 errors (337 public, 317 private, all 31 shops) gets one root cause, checked in this order:

| Share of all questions (%) | Public | Private |
|---|---:|---:|
| **Correct (accuracy)** | **66.3** | **36.6** |
| Selection: a candidate was right but lost the vote | 8.4 | 9.0 |
| Data: the organizer produced wrong or missing data | 5.9 | 14.0 |
| Knowledge: business rule or term missed | 5.8 | 15.0 |
| Reasoning: wrong SQL | 13.6 | 25.4 |
| Oracle@7 | 74.7 | 45.6 |

Labels come from an LLM-assisted procedure. A second, blind LLM annotator checked 60 of them (κ = 0.64, or 0.49 without Selection); no human annotation was involved.

- From public to private, accuracy falls by 29.7 points and Oracle@7 by 29.1, while voting losses stay similar (8.4 vs. 9.0). Most of the gap comes from questions where none of the seven candidates is correct.
- Data and Knowledge errors grow the most, from 11.7% to 29.0% of all questions, followed by Reasoning (13.6% to 25.4%).
- Five causes explain 105 of the 317 private errors: unmapped informal cancellation terms, unfilled merged cells, a dropped sheet header, duplicate rows and a duplicated bank file. Per-shop private accuracy ranges from 10% to 100% (10% to 80% among the 15 shops with errors).
- The semantic guards miss order-level double counting over multi-SKU rows (26 errors: 13 public, 13 private).
- The rules were developed on the public set, so the private score is the more faithful estimate for unseen shops. As the private gold labels were used for this analysis, no fix derived from it is reported.

### Limitations

- **Cost.** Seven generation calls per question, plus up to two repair rounds per failing candidate (0.25–0.49 candidates refined per question; about 20 s per question on one RTX 3090 Ti). Latency was measured only at N = 7.
- **Confounds.** Qwen3.5-9B is newer than the Qwen2.5-Coder models behind most English baselines. ViText2SQL and MultiSpider-VI share source questions, and an audit flagged 18.7% of 700 ViText2SQL samples as noisy and 13.9% as affected by schema drift, so small differences should be read with care. Hyperparameters tuned on ViText2SQL dev may indirectly benefit MultiSpider-VI.
- **Scope.** One backbone (Qwen3.5-9B) and one run per setting. There is no equal-budget single-strategy baseline (e.g., 7×DC) under the same M-Schema, refinement and voting, and CoT + Maj@7 differs in both schema format and refinement.
- **DataMate.** The enterprise rules are hand-written, and only the database organizer is ablated, not each auxiliary component. Robustness to unseen schemas and business rules is far from solved (36.60% on the private test).

## Implementation notes

These notes describe how the code and the experiments differ from, or go beyond, the text of the paper.

**Experiments**
- **Self-refinement on test.** The 85.12 is the refined greedy DC branch (3-shot, thinking on), while the row above is 5-shot with thinking off. Self-refinement alone gives +3.62 (81.50 to 85.12); the other +5.50 comes from the change of prompt, number of examples and thinking mode.
- **Thinking mode.** Our Qwen3.5-9B baselines, including zero-shot, run with thinking off; the five DC and QP candidates of ViEdge-SQL run with thinking on. The zero-shot comparison therefore does not isolate the pipeline's gain.
- **CoT + Maj@7.** 86 questions (2 dev, 84 test) timed out and count as wrong, so this baseline is underestimated (at most 76.89 on test).
- **Gemini baseline.** Our Vietnamese adaptation of DAIL-SQL, with value retrieval and draft SQL from Qwen3-4B.
- **BIRD.** These runs add the evidence text, column descriptions, quoted identifiers, a 30 s timeout and their own SQL clean-up (`scripts/run_bird.py`). Few-shot examples come from the Spider training questions.
- **English–Vietnamese gap.** The 5.70 points compare two scorers (see [Scorers](#scorers)). With a single scorer the gap is 5.80 points with `src/evaluator.py` (87.91 vs. 82.11) or 5.60 points with the test-suite comparison (87.81 vs. 82.21).
- **Hardware.** The seven-candidate ViText2SQL and MultiSpider-VI runs used Kaggle 2×T4 (fp16), not one RTX 3090 Ti as stated in the paper (see [Serve the model](#3-serve-the-model)). The latency in [Limitations](#limitations) (about 20 s per question on one RTX 3090 Ti) is taken from the paper; no timing log for it is included here.
- **Preliminary M-Schema vs. DDL scores.** 77.25 and 75.37 come from Qwen3.5-9B, not Qwen3-4B. On test, DDL is ahead (76.10 vs. 75.47; runs `qwen3_5_9b_ddl_v2` and `qwen3_5_9b_mschema_v3` in `docs/BENCHMARK_RESULTS_phong.md`).

**Code**
- **Soft-error repair.** A repaired query is kept only if it returns rows and keeps the original query structure (`src/multi_generator.py`).
- **Small enum columns.** Value grounding adds at most 3 values of a column with 2–4 distinct values, not all of them; columns with 2–5 values also get descriptions and sample values in the schema, not only the columns in S_ret (`src/mschema_preproc.py`).
- **Regex hints.** The prompt also contains a `[Hint]` block built by regular expressions from amounts and phrases such as "triệu" or "ít nhất" (`src/multi_generator.py`).
- **Voting details.** Results are compared after rounding floats, but an integer and an equal float (60 and 60.0) still form two clusters; an empty response (or one that is empty after clean-up) becomes `SELECT 1`, which returns one row and still takes part in the vote; a non-empty response without SQL is executed as is and goes to hard-error repair. The reported scores come from this code, so it is left unchanged.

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

The paper states that ViText2SQL and MultiSpider-VI ran on one RTX 3090 Ti (24 GB). This holds only for the single-configuration ablation runs (`scripts/*.sbatch`). The seven-candidate runs behind the reported ViEdge-SQL scores were served by Kaggle 2×T4 (fp16, tensor parallelism 2), as were BIRD, Spider and the open baselines. The seven-candidate runner `scripts/run_multi_generator_v2.py` sends requests to the servers listed in `kaggle_run/endpoints.json`.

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
| DAIL-SQL 5-shot | `scripts/run_benchmark.py --backend vllm --vllm-url http://127.0.0.1:8000 --model qwen3.5-9b --modes M4_dail_qmask_5shot --out-tag dail_5shot` |
| + Adaptive M-Schema | `scripts/run_mschema_benchmark.py --vllm-url http://127.0.0.1:8000 --index-subdir bge_m3_indices_v3 --v3-mode --modes P2_mschema_qmask_5shot --out-tag mschema` |
| + Strict system prompt | the same command with `--strict-sys-prompt --out-tag strict` |
| + Execution-guided self-refinement | dev: `scripts/run_self_refine.py --vllm-url http://127.0.0.1:8000`; test: `dc_greedy` branch in the results of step 4 |
| + 7 candidates, weighted voting | step 4 |
| Gemini baseline | `scripts/run_benchmark.py --backend gemini`, with the API keys in `.env` |
| Zero-shot on Spider and BIRD | `scripts/build_zeroshot_prompts.py` → `kaggle/zeroshot_kernel/run.py` → `scripts/score_zeroshot.py` |
| Other ViText2SQL baselines | `baselines/` writes the SQL files; `baselines/eval_ex_phong.py` scores them with the same scorer as ViEdge-SQL; `baselines/table1_phong.py` builds the table |

#### Scorers

ViText2SQL and MultiSpider-VI use `src/evaluator.py`. Spider uses `baselines/eval_ex_multispider.py`, which relies on [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval). BIRD uses `scripts/eval_bird.py`, which follows the official rule with a 30 s timeout.

#### Paths to adapt

- `baselines/` and the Spider scorer read a `data/` folder *next to* the repository: `../data/spider_data`, `../data/ViText2SQL`, `../data/test-suite-sql-eval`.
- Shell scripts in `baselines/` call that folder by its old name `code/`. Run `ln -s baselines code` before using them.
- The `.sh` and `.sbatch` files and the Kaggle push scripts still contain absolute paths of our machines.
