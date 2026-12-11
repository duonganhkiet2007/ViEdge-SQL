# ViText2SQL — DAIL-SQL-Vi Benchmark Results

## Run: `gemini_3_1_flash_lite`

### Split: `TEST`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M5: Full DAIL-SQL-Vi 5-shot (MQS + Pre-SQL >= 0.85) | **71.38%** | **86.90%** | 98.22% | 90.3 / 94.8 | 73.8 / 86.9 | 63.9 / 83.0 | 48.5 / 81.0 | 107.7s |

## Run: `qwen3_4b_base`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0: Basic Text Schema (0-shot) | **38.05%** | **50.31%** | 82.39% | 59.0 / 59.4 | 36.0 / 52.8 | 25.1 / 37.2 | 20.2 / 43.1 | 233.8s |
| M1: DAIL Code Repr `CREATE TABLE` (0-shot) | **44.13%** | **57.76%** | 88.57% | 74.3 / 68.7 | 42.5 / 58.8 | 24.6 / 44.5 | 15.6 / 52.3 | 183.5s |
| M2: + Vietnamese Schema Linking (0-shot) | **41.82%** | **52.20%** | 90.78% | 61.9 / 55.0 | 41.0 / 54.1 | 30.4 / 48.7 | 19.3 / 45.0 | 220.3s |
| M3: + Cross-lingual Value Retrieval (0-shot) | **43.40%** | **58.39%** | 92.24% | 64.3 / 63.0 | 46.2 / 61.7 | 24.1 / 49.2 | 19.3 / 51.4 | 277.5s |
| M4: + Masked Q-Sim 5-shot (DAIL Org, Phase 1) | **56.81%** | **70.34%** | 91.09% | 80.3 / 79.1 | 53.8 / 72.3 | 44.5 / 63.4 | 35.8 / 55.0 | 472.6s |
| M5: Full DAIL-SQL-Vi 5-shot (MQS + Pre-SQL >= 0.85) | **57.13%** | **71.70%** | 92.56% | 81.1 / 79.9 | 54.8 / 75.6 | 43.5 / 61.3 | 34.9 / 56.9 | 364.0s |

### Split: `TEST`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0: Basic Text Schema (0-shot) | **30.77%** | **52.36%** | 80.40% | 59.5 / 65.7 | 29.4 / 53.7 | 21.1 / 46.4 | 6.9 / 38.4 | 463.8s |
| M1: DAIL Code Repr `CREATE TABLE` (0-shot) | **37.32%** | **57.65%** | 85.12% | 75.1 / 72.2 | 35.3 / 57.6 | 23.3 / 53.9 | 8.2 / 42.3 | 371.4s |
| M2: + Vietnamese Schema Linking (0-shot) | **34.96%** | **55.56%** | 88.21% | 65.4 / 68.7 | 35.9 / 54.2 | 20.3 / 53.4 | 9.2 / 43.6 | 457.3s |
| M3: + Cross-lingual Value Retrieval (0-shot) | **37.05%** | **61.16%** | 88.89% | 67.3 / 77.7 | 40.0 / 62.5 | 19.1 / 54.1 | 10.8 / 43.9 | 582.3s |
| M4: + Masked Q-Sim 5-shot (DAIL Org, Phase 1) | **46.07%** | **69.13%** | 87.26% | 80.0 / 85.7 | 43.5 / 67.7 | 35.6 / 67.2 | 19.0 / 52.5 | 1119.1s |
| M5: Full DAIL-SQL-Vi 5-shot (MQS + Pre-SQL >= 0.85) | **45.86%** | **68.71%** | 88.10% | 79.1 / 85.7 | 43.1 / 68.0 | 35.6 / 66.9 | 20.0 / 49.2 | 125.8s |

## Run: `qwen3_5_9b_base`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M4: + Masked Q-Sim 5-shot (DAIL Org, Phase 1) | **66.77%** | **75.79%** | 95.60% | 83.5 / 79.5 | 67.9 / 77.5 | 53.4 / 71.7 | 47.7 / 67.9 | 391.0s |
| M5: Full DAIL-SQL-Vi 5-shot (MQS + Pre-SQL >= 0.85) | **64.88%** | **75.68%** | 95.07% | 85.1 / 80.7 | 65.4 / 77.0 | 47.6 / 70.2 | 46.8 / 68.8 | 517.0s |

### Split: `TEST`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M4: + Masked Q-Sim 5-shot (DAIL Org, Phase 1) | **60.27%** | **76.73%** | 93.29% | 83.8 / 85.9 | 62.3 / 76.9 | 51.4 / 74.7 | 34.1 / 66.2 | 875.2s |
| M5: Full DAIL-SQL-Vi 5-shot (MQS + Pre-SQL >= 0.85) | **58.23%** | **76.73%** | 94.03% | 83.5 / 84.9 | 58.5 / 76.2 | 50.4 / 75.9 | 32.5 / 67.5 | 1098.1s |

## Run: `qwen3_5_9b_ddl_v2`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1) | **68.34%** | **75.37%** | 94.76% | 90.4 / 84.7 | 70.4 / 76.5 | 49.2 / 66.5 | 44.0 / 65.1 | 640.8s |

### Split: `TEST`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1) | **57.29%** | **76.10%** | 91.93% | 84.9 / 85.2 | 61.0 / 77.2 | 43.6 / 72.9 | 27.2 / 64.9 | 1384.9s |

## Run: `qwen3_5_9b_mschema_v2`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1: New Preproc (BGE-M3 + BM25/LCS + Adaptive M-Schema, 0-shot) | **53.67%** | **67.82%** | 93.29% | 81.9 / 77.1 | 55.8 / 70.9 | 31.4 / 57.6 | 20.2 / 53.2 | 483.0s |
| P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1) | **69.29%** | **77.15%** | 94.23% | 90.4 / 84.3 | 72.1 / 80.0 | 50.3 / 70.2 | 44.0 / 62.4 | 556.1s |

### Split: `TEST`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1: New Preproc (BGE-M3 + BM25/LCS + Adaptive M-Schema, 0-shot) | **48.11%** | **71.80%** | 92.45% | 79.3 / 82.1 | 54.3 / 75.1 | 27.3 / 65.4 | 16.1 / 57.4 | 1115.0s |
| P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1) | **57.44%** | **75.42%** | 92.45% | 84.2 / 85.4 | 62.9 / 76.9 | 41.6 / 71.7 | 26.9 / 62.6 | 1318.5s |

## Run: `qwen3_5_9b_mschema_v3`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1) | **68.66%** | **77.25%** | 95.60% | 90.4 / 84.3 | 70.9 / 79.0 | 50.8 / 70.7 | 42.2 / 66.1 | 730.8s |

### Split: `TEST`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1) | **57.39%** | **75.47%** | 91.67% | 84.9 / 85.4 | 61.8 / 76.5 | 41.4 / 72.2 | 28.9 / 63.3 | 1589.6s |

## Run: `qwen3_5_9b_mschema_v3_1_nopresql`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## Run: `qwen3_5_9b_mschema_v3_nopresql`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

### Split: `TEST`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## Run: `qwen3_5_9b_multispider_vi_v3`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1: New Preproc (BGE-M3 + BM25/LCS + Adaptive M-Schema, 0-shot) | **43.42%** | **69.25%** | 95.16% | 77.0 / 85.1 | 45.5 / 73.1 | 25.3 / 55.8 | 6.6 / 49.4 | 492.5s |
| P2: New Preproc + BGE-M3 DAIL 5-shot (Pre-SQL from P1) | **60.06%** | **74.56%** | 95.65% | 89.9 / 89.9 | 63.0 / 77.3 | 47.1 / 68.4 | 21.1 / 50.6 | 505.3s |

## Run: `qwen3_5_9b_v3_sysprompt`

### Split: `DEV`

| Mode | Overall EM | Overall EX | Valid SQL | Easy (EM/EX) | Medium (EM/EX) | Hard (EM/EX) | Extra (EM/EX) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
