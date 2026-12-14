<div align="center">

# ViEdge-SQL

<h3>Empowering Small Language Models with a Training-Free Core<br>for Vietnamese Enterprise Text-to-SQL</h3>

Hai Phong Nguyen &nbsp;·&nbsp; Anh Kiet Duong &nbsp;·&nbsp; Duc Nhan Le &nbsp;·&nbsp; Tien Do &nbsp;·&nbsp; Thanh Duc Ngo<br>
<sub>University of Information Technology, Vietnam National University Ho Chi Minh City</sub>

<p>
<img alt="Conference: ICIIT 2027" src="https://img.shields.io/badge/Conference-ICIIT%202027-257de0?style=flat-square">
<img alt="Model: Qwen3.5-9B" src="https://img.shields.io/badge/Model-Qwen3.5--9B-6a4ce2?style=flat-square">
<img alt="Core pipeline: training-free" src="https://img.shields.io/badge/Core%20pipeline-training--free-008a17?style=flat-square">
<img alt="Python: 3.11" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python&logoColor=white">
<img alt="vLLM: 0.17.0" src="https://img.shields.io/badge/vLLM-0.17.0-5f666d?style=flat-square">
</p>

[**Pipeline**](#pipeline) &nbsp;•&nbsp; [**Results**](#results) &nbsp;•&nbsp; [**Repository layout**](#repository-layout) &nbsp;•&nbsp; [**How to run**](#how-to-run) &nbsp;•&nbsp; [**Citation**](#citation)

</div>

ViEdge-SQL turns Vietnamese questions into SQL with a local 9B model on one consumer GPU. Its core pipeline needs no training: it combines LLM-free pre-processing, seven candidates from three reasoning strategies, execution-guided repair, and weighted voting.

<div align="center">

| ViText2SQL test | MultiSpider-VI dev | Spider dev | BIRD dev | DataMate public / private |
|:---:|:---:|:---:|:---:|:---:|
| **87.42** | **82.11** | **87.81** | **66.62** | **65.90 / 38.80** |

<p><sub>Execution accuracy (EX, %). DataMate uses the enterprise extension.</sub></p>

</div>

This repository holds the code of the core pipeline and of the benchmark experiments. It contains no dataset, database, prompt, prediction or API key.

## Pipeline

![ViEdge-SQL pipeline: pre-processing, candidate generation and self-refinement, weighted voting](docs/figures/pipeline.png)

The question normalizer and database organizer on the left are used for DataMate only.

**Stage 1: Pre-processing, without any LLM call**
- *Value grounding* finds database values mentioned in the question. It combines BGE-M3 similarity with BM25 on accented and unaccented text, so a question typed without diacritics can still match.
- *Schema linking and Adaptive M-Schema* rank the columns. Schemas under 90 columns keep every column and only mark the relevant ones; larger schemas are pruned, and foreign-key paths are kept.
- *Masked few-shot* retrieves the three most similar training questions after masking names and values. Examples come only from the benchmark's own training split.

**Stage 2: Seven candidates in one wave**

| Strategy | Candidates | Temperature | Thinking | Voting weight |
|---|:---:|---|:---:|:---:|
| Divide-and-Conquer CoT (DC) | 3 | 0.0, 0.6, 0.6 | on | 1.0 |
| Query-plan CoT (QP) | 2 | 0.0, 0.6 | on | 1.0 |
| Program-of-Thought (PoT), Pandas sketch → SQL | 2 | 0.2, 0.6 | off | 0.5 |

**Stage 3: Execution-guided self-refine.** Every candidate is executed. A query that fails gets up to two repair rounds with the database error message. A query that returns nothing, or only NULLs, gets one round with the nearest values that exist in the database.

**Stage 4: Weighted execution voting.** Candidates with the same result form a cluster, scored by the sum of their weights, minus 0.25 if every member had to be repaired. Non-empty clusters rank first, and ties favour a greedy candidate. No extra LLM call is needed.

### Enterprise extension (DataMate)

DataMate shops are folders of Excel, CSV and SQLite files with informal questions and unwritten business rules. Four modules wrap the core pipeline:

- **Database organizer**: cleans the files (headers, total rows, Vietnamese number and date formats), merges period-split sheets into one DuckDB database, then adds business views and infers joins.
- **Question normalizer**: masks dates, numbers and codes, rewrites informal Vietnamese with a Qwen3-4B LoRA adapter, then restores the masked parts. This is the only trained component.
- **Rules and dates in the prompt**: README and rulebook lines, and a resolver that turns relative dates into absolute ranges.
- **Semantic guards and selector bonus**: an extra repair trigger for queries that run but look wrong, and a small tie-breaking bonus in voting.

![Question normalizer examples: raw, masked, normalized, restored](docs/figures/normalizer.png)

> The enterprise modules, the LoRA adapter and its training pairs are not in this repository yet. The paper plans their release as far as the source licenses allow.

## Results

All numbers are EX in %. Each configuration was run once. Open "Exact numbers" under a chart for the full table, where bold marks the best score in a column.

### ViText2SQL (954 dev / 1,908 test questions)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart_vitext2sql_dark.svg">
  <img src="docs/figures/chart_vitext2sql_light.svg" width="880" alt="ViText2SQL test and dev EX: ViEdge-SQL leads on test with 87.42 and is second on dev with 85.85">
</picture>
</p>

<details>
<summary>Exact numbers</summary>

| Method | Dev | Test |
|---|---:|---:|
| Zero-shot (Qwen3.5-9B) | 61.95 | 64.47 |
| ViR² (Qwen3.5-9B) | 66.77 | 64.88 |
| CoT + Maj@7 (Qwen3.5-9B) | 68.45 | 72.48 |
| MAC-SQL (Qwen3.5-9B) | 66.46 | 74.16 |
| OmniSQL-7B (fine-tuned) | 72.12 | 72.06 |
| DAIL-SQL + Gemini 3.1 Flash Lite (API) | **88.16** | 86.90 |
| **ViEdge-SQL (Qwen3.5-9B)** | 85.85 | **87.42** |

</details>

Systems marked 9B run on the same Qwen3.5-9B. ViEdge-SQL is more than 13 points above the best open-weight baseline on both splits. Its predictions execute without error on 100.00% of dev and 99.95% of test.

### MultiSpider-VI and Spider dev (1,034 parallel questions)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart_multispider_dark.svg">
  <img src="docs/figures/chart_multispider_light.svg" width="880" alt="MultiSpider-VI dev EX: DAIL-SQL with GPT-4o 82.37, ViEdge-SQL 82.11">
</picture>
</p>

On the same questions in English (Spider dev), ViEdge-SQL reaches 87.81.

<details>
<summary>Exact numbers</summary>

| Method | Deployment | EX |
|---|---|---:|
| DeepSeek-R1-Distill-Qwen-32B | open, 32B | 76.69 |
| Qwen2.5-Coder-7B + QLoRA | fine-tuned, 7B | 79.9 |
| COLA + DeepSeek-R1-Distill-Llama-70B | open, 70B | 82.04 |
| COLA + OpenAI-o1-1217 | API | 82.15 |
| DAIL-SQL + GPT-4o | API | **82.37** |
| **ViEdge-SQL**, MultiSpider-VI dev | open, 9B | 82.11 |
| ViEdge-SQL, the same questions in English (Spider dev) | open, 9B | 87.81 |

</details>

Baseline numbers are taken from the cited papers.

### English benchmarks (dev sets, models up to 15B)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart_english_dark.svg">
  <img src="docs/figures/chart_english_light.svg" width="880" alt="BIRD dev and Spider dev EX for systems up to 15B: ViEdge-SQL 66.62 on BIRD and 87.81 on Spider">
</picture>
</p>

<details>
<summary>Exact numbers, with the number of candidates</summary>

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

</details>

TF: training-free. SFT / RL: supervised / reinforcement fine-tuning. BIRD is run with evidence. Except for ViEdge-SQL and "zero-shot, our prompt", numbers come from the cited papers, and Spider scores there may use the test-suite variant of EX, so treat the comparison as approximate.

### Ablation on ViText2SQL

Components are added one at a time, each on top of the previous ones.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart_ablation_dark.svg">
  <img src="docs/figures/chart_ablation_light.svg" width="880" alt="Ablation on ViText2SQL: EX rises from 75.79 to 85.85 on dev and from 76.73 to 87.42 on test">
</picture>
</p>

<details>
<summary>Exact numbers and gains</summary>

| Configuration | Dev | Δ | Test | Δ |
|---|---:|---:|---:|---:|
| DAIL-SQL 5-shot + value retrieval | 75.79 | | 76.73 | |
| + Adaptive M-Schema | 77.04 | +1.25 | 75.26 | −1.47 |
| + Strict system prompt | 78.41 | +1.37 | 76.00 | +0.74 |
| + Execution-guided self-refine | 82.70 | +4.29 | 85.12 | +9.12 |
| + 7 branches + weighted voting | **85.85** | +3.15 | **87.42** | +2.30 |

</details>

The 85.12 on test is the refined greedy DC branch of the full run (3-shot, thinking on), so that step also includes the change of prompt strategy. On dev, 82.70 comes from adding self-refine alone.

### How many candidates are needed?

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart_candidates_dark.svg">
  <img src="docs/figures/chart_candidates_light.svg" width="880" alt="EX and Oracle@N against the number of candidates N">
</picture>
</p>

Oracle@N is the share of questions where at least one of the N candidates is correct.

<details>
<summary>Exact numbers</summary>

| | ViText2SQL dev | ViText2SQL test | MultiSpider-VI dev |
|---|---:|---:|---:|
| EX, N = 1 (one greedy DC) | 82.70 | 85.12 | 79.59 |
| EX, N = 3 (1 DC + 1 QP + 1 PoT) | 84.38 | 86.74 | 81.33 |
| EX, N = 5 (3 DC + 2 QP) | 85.43 | 87.42 | 81.53 |
| EX, N = 7 (full) | 85.85 | 87.42 | 82.11 |
| Oracle@7 | 91.72 | 92.14 | 89.07 |

</details>

Going from one to seven candidates helps on all three sets (exact McNemar test, p < 0.001). The last step, from five to seven, is not statistically significant on any of them (p ≥ 0.18).

### Zalo AI DataMate

The public test has 1,000 questions over 14 shops. The private test has 500 questions over 17 other, unseen shops.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/chart_datamate_dark.svg">
  <img src="docs/figures/chart_datamate_light.svg" width="880" alt="DataMate outcomes: 65.9 percent correct on the public test, 38.8 percent on the private test">
</picture>
</p>

- **Selection**: a candidate was right but lost the vote.
- **Data**: the files were cleaned or organized wrongly.
- **Knowledge**: a business rule or term was missed.
- **Reasoning**: the SQL is wrong for another reason.

<details>
<summary>Exact numbers</summary>

| Share of all questions (%) | Public | Private |
|---|---:|---:|
| **Correct (accuracy)** | **65.9** | **38.8** |
| Selection: a candidate was right but lost the vote | 9.3 | 8.2 |
| Data: file cleaning or organizer error | 5.7 | 13.4 |
| Knowledge: business rule or term missed | 6.5 | 17.4 |
| Reasoning: wrong SQL | 12.5 | 22.2 |
| Oracle@7 | 75.2 | 47.0 |

</details>

The public Data, Knowledge and Reasoning shares are estimated from a labeled sample of 120 errors. Most of the drop on unseen shops comes from questions where none of the seven candidates is correct.

**Enterprise ablation (run after the paper, December 14, 2026)**

| Configuration | Private test | Correct |
|---|---:|---:|
| Full system | 38.80 | 194 / 500 |
| Without the database organizer | 11.60 | 58 / 500 |

Without the organizer, every Excel sheet, CSV file and SQLite table is loaded as is into DuckDB: no header detection, no number or date cleaning, no merged sheets, no business views or joins. Everything else is unchanged. Modules that rely on the organizer's views lose that support too, so the 27.2-point gap measures the organizer together with what depends on it. This is a single run. The same ablation on the public test, and the ablation without the question normalizer, are not finished.

### Limitations

- One backbone (Qwen3.5-9B) and one run per configuration.
- Seven generation calls plus repairs take about 20 s per question on one RTX 3090 Ti (24 GB).
- MultiSpider-VI shares source questions with ViText2SQL, whose dev set was used for all design choices.
- Unseen business rules and messy files remain hard: 38.80% on the DataMate private test.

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
| + 7 branches + voting | step 4 |
| Gemini baseline | `scripts/run_benchmark.py --backend gemini`, with the API keys in `.env` |
| Zero-shot on Spider and BIRD | `scripts/build_zeroshot_prompts.py` → `kaggle/zeroshot_kernel/run.py` → `scripts/score_zeroshot.py` |
| Other ViText2SQL baselines | `baselines/` writes the SQL files; `baselines/eval_ex_phong.py` scores them with the same scorer as ViEdge-SQL; `baselines/table1_phong.py` builds the table |

**Scorers.** ViText2SQL and MultiSpider-VI use `src/evaluator.py`. Spider uses `baselines/eval_ex_multispider.py`, which relies on [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval). BIRD uses `scripts/eval_bird.py`, which follows the official rule with a 30 s timeout.

**Paths to adapt.**
- `baselines/` and the Spider scorer read a `data/` folder *next to* the repository: `../data/spider_data`, `../data/ViText2SQL`, `../data/test-suite-sql-eval`.
- Shell scripts in `baselines/` call that folder by its old name `code/`. Run `ln -s baselines code` before using them.
- The `.sh` and `.sbatch` files and the Kaggle push scripts still contain absolute paths of our machines.

**Secrets.** API keys and server addresses belong in `.env` and `kaggle_run/endpoints.json`. Both are ignored by git; never commit them.

## Citation

```bibtex
@inproceedings{nguyen2027viedgesql,
  title     = {ViEdge-SQL: Empowering Small Language Models with a Training-Free Core for Vietnamese Enterprise Text-to-SQL},
  author    = {Nguyen, Hai Phong and Duong, Anh Kiet and Le, Duc Nhan and Do, Tien and Ngo, Thanh Duc},
  booktitle = {ICIIT 2027},
  address   = {Ho Chi Minh City, Vietnam},
  year      = {2027}
}
```
