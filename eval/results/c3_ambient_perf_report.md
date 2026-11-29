# C3 Zero-LLM Ambient Planner Stress Benchmark Report

| Provenance Field | Value |
| :--- | :--- |
| `engine` | `UnifiedMemoryEngine (AmbientPlanner)` |
| `extractor_model` | `none (enforced max_calls=0)` |
| `reader_model` | `none (enforced max_calls=0)` |
| `judge` | `deterministic-assertion` |
| `judge_prompt_version` | `hindsight-aligned-v1` |
| `embedder` | `none (zero-vector hot path)` |
| `reranker` | `none (deterministic lexical + code-anchor)` |
| `top_k` | `10` |
| `token_budget` | `2048` |
| `split` | `full` |
| `protocol` | `C3 Ambient Stress Benchmark (G4 latency & zero-LLM gate)` |
| `protocol_version` | `1.0.0` |
| `protocol_sha256` | `e232828db8cf2bc690f5f32ed4bd8a6b87b2a96ae56b5e4ae479f686f6ba5db4` |
| `granularity` | `fact + code-anchor` |
| `commit_hash` | `4810593-dirty` |
| `seed` | `42` |
| `dataset` | `synthetic_ambient_corpus(facts=1000, queries=240)` |
| `dataset_sha256` | `synthetic/in-memory` |
| `timestamp_utc` | `2026-11-29T05:18:53Z` |

- **Gate Status**: `PASS`
- **Corpus**: `1000` facts/rules/anchors (ingested in `0.794s`), `10` marked stale, `240` ambient queries

| Metric | Measured Value | Target / Invariant |
| :--- | ---: | :--- |
| Total LLM Calls | **0** | `== 0` (G4 hard invariant) |
| Latency Avg | 2.696 ms | millisecond-class |
| Latency P50 | 2.329 ms | millisecond-class |
| Latency **P95** | **5.516 ms** | `< 50 ms` (G4 ambient SLA) |
| Latency P99 | 5.898 ms | millisecond-class |
| Avg Injected Tokens | 153.4 | `<= ambient_token_budget` |
| Fresh Anchor Recall | 100.00% | `100%` |
| Stale Rule Leak Rate | 0.00% | `0.00%` |
| False Injection Rate | 0.00% | `0.00%` |
