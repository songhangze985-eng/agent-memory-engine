# Frozen-Protocol End-to-End QA Baseline Report

- **Protocol**: `eval/protocol.yaml` (`version=1.0.0`, `sha256=e232828db8cf2bc6...`)
- **Split**: `dev` (`dev_ratio=0.25`) | **Seeds**: `[42]` | **Arms**: `['unified']`

## Cross-Arm Summary

| Benchmark | Arm | Split | Seeds | QA Acc (Mean) | Spread (Min–Max) | Turn R@10 | Avg Tokens | P95 ms |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `longmemeval` | `unified` | `dev` | `[42]` | **42.50%** | single-seed | 83.33% | 1955.8 | 50.94 |
| `locomo` | `unified` | `dev` | `[42]` | **15.00%** | single-seed | 56.08% | 1800.5 | 23.04 |

## LongMemEval-S — `unified`

| Provenance Field | Value |
| :--- | :--- |
| `engine` | `unified` |
| `extractor_model` | `DeterministicRuleExtractor` |
| `reader_model` | `MockLLMClient/DeterministicReader` |
| `judge` | `deterministic-v1` |
| `judge_prompt_version` | `hindsight-aligned-v1` |
| `embedder` | `onnx-fastembed-v1:BAAI/bge-small-en-v1.5` |
| `reranker` | `CalibratedLocalReranker` |
| `top_k` | `10` |
| `token_budget` | `2048` |
| `split` | `dev` |
| `protocol` | `LongMemEval-S end-to-end QA + turn-level retrieval + 6-bucket attribution` |
| `protocol_version` | `1.0.0` |
| `protocol_sha256` | `e232828db8cf2bc690f5f32ed4bd8a6b87b2a96ae56b5e4ae479f686f6ba5db4` |
| `granularity` | `turn-level (primary); session-level supplementary` |
| `commit_hash` | `9672ebe-dirty` |
| `seed` | `42` |
| `dataset` | `LongMemEval-S (dev, n=40)` |
| `dataset_sha256` | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| `timestamp_utc` | `2026-11-29T07:51:50Z` |

| Category | N | QA Acc | Turn R@5 | Turn R@10 | Turn MRR@10 | Supp. Session R@10 | Update Dom | Avg Tokens | P95 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 40 | **42.50%** | 76.47% | 83.33% | 0.7304 | 87.99% | 33.33% | 1955.8 | 50.94 |
| *Answerable Only* | 34 | **47.06%** | 76.47% | 83.33% | 0.7304 | 87.99% | 33.33% | 2000.2 | 51.03 |
| `single-session-user` | 6 | **100.00%** | 91.67% | 91.67% | 0.9167 | 100.00% | — | 2043.2 | 43.02 |
| `single-session-assistant` | 5 | **80.00%** | 80.00% | 100.00% | 0.6333 | 100.00% | — | 2042.4 | 47.25 |
| `single-session-preference` | 5 | **0.00%** | 73.33% | 73.33% | 0.5667 | 100.00% | — | 2045.0 | 45.59 |
| `knowledge-update` | 6 | **50.00%** | 83.33% | 83.33% | 0.7222 | 100.00% | 33.33% | 2045.8 | 49.84 |
| `temporal-reasoning` | 6 | **50.00%** | 77.78% | 77.78% | 0.7500 | 56.94% | — | 1795.3 | 52.85 |
| `multi-session` | 6 | **0.00%** | 52.78% | 75.00% | 0.7500 | 75.00% | — | 2044.0 | 48.20 |
| `abstention` | 6 | **16.67%** | — | — | — | — | — | 1704.2 | 43.23 |

### Error Attribution (23 wrong / 40 total)

| Failure Bucket | Count | Share of Errors |
| :--- | ---: | ---: |
| `extraction_miss` | 0 | 0.00% |
| `recall_miss` | 3 | 13.04% |
| `ranking_drop` | 1 | 4.35% |
| `assembly_truncation` | 0 | 0.00% |
| `reasoning_error` | 15 | 65.22% |
| `judge_noise` | 4 | 17.39% |

## LoCoMo — `unified`

| Provenance Field | Value |
| :--- | :--- |
| `engine` | `unified` |
| `extractor_model` | `DeterministicRuleExtractor` |
| `reader_model` | `MockLLMClient/DeterministicReader` |
| `judge` | `deterministic-v1` |
| `judge_prompt_version` | `hindsight-aligned-v1` |
| `embedder` | `onnx-fastembed-v1:BAAI/bge-small-en-v1.5` |
| `reranker` | `CalibratedLocalReranker` |
| `top_k` | `10` |
| `token_budget` | `2048` |
| `split` | `dev` |
| `protocol` | `LoCoMo end-to-end QA + turn-level retrieval + 6-bucket attribution` |
| `protocol_version` | `1.0.0` |
| `protocol_sha256` | `e232828db8cf2bc690f5f32ed4bd8a6b87b2a96ae56b5e4ae479f686f6ba5db4` |
| `granularity` | `turn-level (primary); session-level supplementary` |
| `commit_hash` | `9672ebe-dirty` |
| `seed` | `42` |
| `dataset` | `LoCoMo (dev, n=80)` |
| `dataset_sha256` | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
| `timestamp_utc` | `2026-11-29T07:52:36Z` |

| Category | N | QA Acc | Turn R@5 | Turn R@10 | Turn MRR@10 | Supp. Session R@10 | Update Dom | Avg Tokens | P95 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 80 | **15.00%** | 50.21% | 56.08% | 0.4936 | 88.83% | — | 1800.5 | 23.04 |
| *Answerable Only* | 64 | **15.62%** | 50.21% | 56.08% | 0.4936 | 88.83% | — | 1840.2 | 23.26 |
| `1 multi-hop` | 16 | **6.25%** | 25.82% | 35.42% | 0.3429 | 70.94% | — | 1751.3 | 24.88 |
| `2 temporal` | 16 | **18.75%** | 66.67% | 66.67% | 0.5146 | 96.88% | — | 1959.9 | 20.57 |
| `3 open-domain` | 16 | **6.25%** | 38.89% | 46.67% | 0.4667 | 87.18% | — | 1733.6 | 18.47 |
| `4 single-hop` | 16 | **31.25%** | 68.75% | 75.00% | 0.6484 | 100.00% | — | 1916.0 | 24.32 |
| `5 adversarial` | 16 | **12.50%** | — | — | — | — | — | 1641.8 | 18.71 |

### Error Attribution (68 wrong / 80 total)

| Failure Bucket | Count | Share of Errors |
| :--- | ---: | ---: |
| `extraction_miss` | 2 | 2.94% |
| `recall_miss` | 14 | 20.59% |
| `ranking_drop` | 0 | 0.00% |
| `assembly_truncation` | 0 | 0.00% |
| `reasoning_error` | 48 | 70.59% |
| `judge_noise` | 4 | 5.88% |
