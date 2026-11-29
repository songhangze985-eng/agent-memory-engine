# Frozen-Protocol End-to-End QA Baseline Report

- **Protocol**: `eval/protocol.yaml` (`version=1.0.0`, `sha256=e232828db8cf2bc6...`)
- **Split**: `full` (`dev_ratio=0.25`) | **Seeds**: `[42]` | **Arms**: `['unified']`

## Cross-Arm Summary

| Benchmark | Arm | Split | Seeds | QA Acc (Mean) | Spread (Min–Max) | Turn R@10 | Avg Tokens | P95 ms |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `longmemeval` | `unified` | `full` | `[42]` | **37.00%** | single-seed | 74.59% | 1916.0 | 105.98 |
| `locomo` | `unified` | `full` | `[42]` | **9.50%** | single-seed | 51.88% | 1863.2 | 37.26 |
| `membench` | `unified` | `full` | `[42]` | **54.00%** | single-seed | 75.86% | 1039.5 | 21.00 |

## LongMemEval-S — `unified`

| Provenance Field | Value |
| :--- | :--- |
| `engine` | `unified` |
| `extractor_model` | `DeterministicRuleExtractor` |
| `reader_model` | `MockLLMClient/DeterministicReader` |
| `judge` | `deterministic-v1` |
| `judge_prompt_version` | `hindsight-aligned-v1` |
| `embedder` | `HashedTfidfEmbedder` |
| `reranker` | `CalibratedLocalReranker` |
| `top_k` | `10` |
| `token_budget` | `2048` |
| `split` | `full` |
| `protocol` | `LongMemEval-S end-to-end QA + turn-level retrieval + 6-bucket attribution` |
| `protocol_version` | `1.0.0` |
| `protocol_sha256` | `e232828db8cf2bc690f5f32ed4bd8a6b87b2a96ae56b5e4ae479f686f6ba5db4` |
| `granularity` | `turn-level (primary); session-level supplementary` |
| `commit_hash` | `4810593-dirty` |
| `seed` | `42` |
| `dataset` | `LongMemEval-S (full, n=100)` |
| `dataset_sha256` | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| `timestamp_utc` | `2026-11-29T05:20:37Z` |

| Category | N | QA Acc | Turn R@5 | Turn R@10 | Turn MRR@10 | Supp. Session R@10 | Update Dom | Avg Tokens | P95 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 100 | **37.00%** | 67.00% | 74.59% | 0.5874 | 88.95% | 50.00% | 1916.0 | 105.98 |
| *Answerable Only* | 86 | **40.70%** | 67.00% | 74.59% | 0.5874 | 88.95% | 50.00% | 1963.5 | 104.34 |
| `single-session-user` | 15 | **60.00%** | 86.67% | 93.33% | 0.7778 | 93.33% | — | 1950.7 | 95.89 |
| `single-session-assistant` | 14 | **64.29%** | 78.57% | 85.71% | 0.4952 | 100.00% | — | 1963.7 | 97.22 |
| `single-session-preference` | 14 | **0.00%** | 20.24% | 30.95% | 0.2018 | 64.29% | — | 1957.2 | 97.02 |
| `knowledge-update` | 14 | **42.86%** | 89.29% | 96.43% | 0.7560 | 96.43% | 50.00% | 1831.1 | 100.84 |
| `temporal-reasoning` | 15 | **46.67%** | 72.22% | 75.56% | 0.6873 | 92.22% | — | 2043.2 | 113.29 |
| `multi-session` | 14 | **28.57%** | 53.21% | 64.17% | 0.5857 | 86.90% | — | 2030.4 | 111.52 |
| `abstention` | 14 | **14.29%** | — | — | — | — | — | 1624.2 | 107.03 |

### Error Attribution (63 wrong / 100 total)

| Failure Bucket | Count | Share of Errors |
| :--- | ---: | ---: |
| `extraction_miss` | 0 | 0.00% |
| `recall_miss` | 3 | 4.76% |
| `ranking_drop` | 3 | 4.76% |
| `assembly_truncation` | 0 | 0.00% |
| `reasoning_error` | 46 | 73.02% |
| `judge_noise` | 11 | 17.46% |

## LoCoMo — `unified`

| Provenance Field | Value |
| :--- | :--- |
| `engine` | `unified` |
| `extractor_model` | `DeterministicRuleExtractor` |
| `reader_model` | `MockLLMClient/DeterministicReader` |
| `judge` | `deterministic-v1` |
| `judge_prompt_version` | `hindsight-aligned-v1` |
| `embedder` | `HashedTfidfEmbedder` |
| `reranker` | `CalibratedLocalReranker` |
| `top_k` | `10` |
| `token_budget` | `2048` |
| `split` | `full` |
| `protocol` | `LoCoMo end-to-end QA + turn-level retrieval + 6-bucket attribution` |
| `protocol_version` | `1.0.0` |
| `protocol_sha256` | `e232828db8cf2bc690f5f32ed4bd8a6b87b2a96ae56b5e4ae479f686f6ba5db4` |
| `granularity` | `turn-level (primary); session-level supplementary` |
| `commit_hash` | `4810593-dirty` |
| `seed` | `42` |
| `dataset` | `LoCoMo (full, n=200)` |
| `dataset_sha256` | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
| `timestamp_utc` | `2026-11-29T05:20:41Z` |

| Category | N | QA Acc | Turn R@5 | Turn R@10 | Turn MRR@10 | Supp. Session R@10 | Update Dom | Avg Tokens | P95 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 200 | **9.50%** | 46.24% | 51.88% | 0.4571 | 79.04% | — | 1863.2 | 37.26 |
| *Answerable Only* | 160 | **11.25%** | 46.24% | 51.88% | 0.4571 | 79.04% | — | 1858.0 | 39.50 |
| `1 multi-hop` | 40 | **5.00%** | 22.94% | 30.70% | 0.4207 | 66.50% | — | 1813.9 | 37.57 |
| `2 temporal` | 40 | **20.00%** | 74.17% | 77.92% | 0.6675 | 86.67% | — | 1837.8 | 33.09 |
| `3 open-domain` | 40 | **0.00%** | 20.95% | 29.73% | 0.2280 | 66.76% | — | 1871.7 | 34.16 |
| `4 single-hop` | 40 | **20.00%** | 65.00% | 67.50% | 0.4950 | 95.00% | — | 1908.5 | 41.10 |
| `5 adversarial` | 40 | **2.50%** | — | — | — | — | — | 1884.0 | 32.69 |

### Error Attribution (181 wrong / 200 total)

| Failure Bucket | Count | Share of Errors |
| :--- | ---: | ---: |
| `extraction_miss` | 1 | 0.55% |
| `recall_miss` | 31 | 17.13% |
| `ranking_drop` | 1 | 0.55% |
| `assembly_truncation` | 0 | 0.00% |
| `reasoning_error` | 137 | 75.69% |
| `judge_noise` | 11 | 6.08% |

## MemBench — `unified`

| Provenance Field | Value |
| :--- | :--- |
| `engine` | `unified` |
| `extractor_model` | `DeterministicRuleExtractor` |
| `reader_model` | `MockLLMClient/DeterministicReader` |
| `judge` | `exact-mcq-match` |
| `judge_prompt_version` | `hindsight-aligned-v1` |
| `embedder` | `HashedTfidfEmbedder` |
| `reranker` | `CalibratedLocalReranker` |
| `top_k` | `10` |
| `token_budget` | `2048` |
| `split` | `full` |
| `protocol` | `MemBench end-to-end MCQ QA + step-level retrieval + 6-bucket attribution` |
| `protocol_version` | `1.0.0` |
| `protocol_sha256` | `e232828db8cf2bc690f5f32ed4bd8a6b87b2a96ae56b5e4ae479f686f6ba5db4` |
| `granularity` | `step-level (identical across all engines)` |
| `commit_hash` | `4810593-dirty` |
| `seed` | `42` |
| `dataset` | `MemBench (n=200, 50/cat)` |
| `dataset_sha256` | `10737d41e6db88a2bc5179dab9598d0cb21abbdffa23376d6336c3e862dc877c` |
| `timestamp_utc` | `2026-11-29T05:20:48Z` |

| Category | N | QA Acc | Turn R@5 | Turn R@10 | Turn MRR@10 | Supp. Session R@10 | Update Dom | Avg Tokens | P95 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 200 | **54.00%** | 59.24% | 75.86% | 0.6944 | 97.50% | — | 1039.5 | 21.00 |
| `participation_factual` | 50 | **46.00%** | 62.47% | 68.40% | 0.6852 | 98.00% | — | 1651.8 | 30.02 |
| `participation_reflective` | 50 | **56.00%** | 51.37% | 79.83% | 0.5247 | 100.00% | — | 1374.5 | 16.41 |
| `observation_factual` | 50 | **68.00%** | 69.58% | 84.60% | 0.7669 | 92.00% | — | 574.9 | 9.25 |
| `observation_reflective` | 50 | **46.00%** | 53.53% | 70.60% | 0.8007 | 100.00% | — | 556.9 | 11.52 |

### Error Attribution (92 wrong / 200 total)

| Failure Bucket | Count | Share of Errors |
| :--- | ---: | ---: |
| `extraction_miss` | 0 | 0.00% |
| `recall_miss` | 4 | 4.35% |
| `ranking_drop` | 0 | 0.00% |
| `assembly_truncation` | 0 | 0.00% |
| `reasoning_error` | 88 | 95.65% |
| `judge_noise` | 0 | 0.00% |
