"""Step 3 Raw-First 6-table consolidation, deletion, throughput & moat-preservation contract tests."""
from __future__ import annotations

import time
from pathlib import Path

from agentmem_core import AgentEvent, CodeAnchor, UnifiedMemoryEngine
from agentmem_core.hosts import SUPPORTED_HOSTS

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_CORE_TABLES = frozenset({
    "raw_turns",
    "memory_rules",
    "memory_fts",
    "memory_vectors",
    "exact_identifiers",
    "fact_code_anchors",
})
EXPECTED_RUNTIME_TABLES = frozenset({"runtime_state"})
EXPECTED_ALL_TABLES = EXPECTED_CORE_TABLES | EXPECTED_RUNTIME_TABLES

REMOVED_LEGACY_FILES = (
    "agentmem_core/notebook.py",
    "prompts/notebook_layout.txt",
    "agentmem_core/anchors.py",
    "agentmem_core/distance.py",
    "agentmem_core/zaxis.py",
    "agentmem_core/timeline.py",
    "agentmem_core/vfs/store.py",
    "agentmem_core/vfs/engine.py",
    "agentmem_core/vfs/index.py",
)

FORBIDDEN_LEGACY_TABLES = frozenset({
    "blocks",
    "facts",
    "facts_fts",
    "facts_cold_fts",
    "fact_anchors",
    "facts_anchor_fts",
    "fact_vectors",
    "fact_entities",
    "timeline",
    "observations",
    "fact_unified_meta",
    "fact_unified_snapshots",
    "fact_slot_supersedes",
    "vfs_nodes",
    "raw_turns_fts",
    "turn_vectors",
    "ingest_idempotency",
    "episode_turn_map",
})


def test_nine_legacy_modules_are_physically_deleted():
    for rel in REMOVED_LEGACY_FILES:
        assert not (REPO_ROOT / rel).exists(), f"Legacy file should be physically deleted: {rel}"


def test_unified_engine_uses_exact_6_core_tables_and_zero_legacy_tables(tmp_path):
    engine = UnifiedMemoryEngine(tmp_path / "six_tables.db")
    try:
        tables = set(engine.store.table_names())
        assert tables == EXPECTED_ALL_TABLES
        assert tables.isdisjoint(FORBIDDEN_LEGACY_TABLES)

        health = engine.health_check()
        assert health["ok"] is True
        assert health["schema"] == "raw-first-6+1-tables"
        assert set(health["core_tables"]) == EXPECTED_CORE_TABLES
        assert set(health["runtime_tables"]) == EXPECTED_RUNTIME_TABLES
        assert set(health["tables"]) == EXPECTED_ALL_TABLES
    finally:
        engine.close()


def test_raw_first_o1_exact_dedup_zero_hot_archive_and_on_demand_cold_export(tmp_path):
    l0_dir = tmp_path / "l0_cold"
    engine = UnifiedMemoryEngine(tmp_path / "dedup.db", transcript_dir=l0_dir)
    try:
        r1 = engine.ingest_turn(
            "My production cluster runs Postgres 16.2 on port 5433.",
            user_id="alice",
            session_id="s1",
            idempotency_key="turn-key-1",
            timestamp=1_700_000_000.0,
        )
        assert r1["raw_first"] is True and r1["deduplicated"] is False

        # O(1) idempotency_key dedup
        r1_dup = engine.ingest_turn(
            "My production cluster runs Postgres 16.2 on port 5433.",
            user_id="alice",
            session_id="s1",
            idempotency_key="turn-key-1",
            timestamp=1_700_000_010.0,
        )
        assert r1_dup["deduplicated"] is True and r1_dup["dedup_level"] == "idempotency_key"
        assert r1_dup["turn_id"] == r1["turn_id"]

        # O(1) exact (session_id, role, content_hash) dedup without vector scan
        r2 = engine.ingest_turn(
            "We deployed FastAPI v0.115.0 with uvicorn workers yesterday.",
            user_id="alice",
            session_id="s1",
            timestamp=1_700_000_020.0,
        )
        r2_dup = engine.ingest_turn(
            "We deployed FastAPI v0.115.0 with uvicorn workers yesterday.",
            user_id="alice",
            session_id="s1",
            timestamp=1_700_000_050.0,
        )
        assert r2_dup["deduplicated"] is True and r2_dup["dedup_level"] == "content_hash"
        assert r2_dup["turn_id"] == r2["turn_id"]

        # Zero hot-path .jsonl.gz files created during ingest_turn!
        gz_before = list(l0_dir.rglob("*.jsonl.gz")) if l0_dir.exists() else []
        assert gz_before == []

        # Explicit archive_cold() exports verbatim raw_turns off the hot path
        exported = engine.archive_cold(user_id="alice")
        assert exported["exported_turns"] == 2
        gz_after = list(l0_dir.rglob("*.jsonl.gz"))
        assert len(gz_after) >= 1
    finally:
        engine.close()


def test_raw_first_1000_turn_write_throughput_and_all_moats(tmp_path):
    engine = UnifiedMemoryEngine(tmp_path / "bench_1000.db")
    try:
        t0 = time.perf_counter()
        for i in range(1000):
            engine.ingest_turn(
                f"Session note {i}: service_{i % 25} uses worker_pool={4 + (i % 8)} on node_{i % 10}.",
                user_id="perf",
                session_id=f"s_{i // 20}",
                timestamp=1_700_000_000.0 + i * 30.0,
            )
        elapsed = time.perf_counter() - t0
        assert elapsed < 3.0, f"1,000-turn Raw-First write took {elapsed:.3f}s (expected < 3.0s)"

        # Moat 1: Exact code identifier + 8-type version zero-confusion on 6-table core
        engine.ingest_turn(
            "Auth middleware in `verify_jwt_v2` requires `pyjwt==2.8.0`.",
            user_id="moat",
            session_id="s1",
            timestamp=1_700_000_100.0,
        )
        hit = engine.recall("What does verify_jwt_v2 require?", user_id="moat")
        assert hit["ranked"] and "2.8.0" in hit["ranked"][0]["plain"]
        miss_ver = engine.recall("What changed in pyjwt==2.9.0?", user_id="moat")
        assert miss_ver["empty_recall"] is True
        assert miss_ver["gate_stats"]["empty_reason"] == "no_exact_version"
        miss_sym = engine.recall("Where is `nonexistent_symbol_xyz` used?", user_id="moat")
        assert miss_sym["empty_recall"] is True
        assert miss_sym["gate_stats"]["empty_reason"] == "no_exact_identifier"

        # Moat 2: Slot supersede directly on raw_turns (30 days later -> Seattle superseded by Austin)
        r_old = engine.ingest_turn("I currently live in Seattle.", user_id="moat", session_id="s1", timestamp=1_700_001_000.0)
        r_new = engine.ingest_turn("I moved and now live in Austin.", user_id="moat", session_id="s2", timestamp=1_700_001_000.0 + 30 * 86400.0)
        assert f"turn:{r_old['turn_id']}" in r_new["superseded_fact_ids"]
        loc = engine.recall("Where do I live now?", user_id="moat", reference_time=1_700_001_000.0 + 31 * 86400.0)
        assert loc["ranked"] and "Austin" in loc["ranked"][0]["plain"]
        assert all("Seattle" not in item["plain"] for item in loc["ranked"])

        # Moat 3: C1/C2/C3 + general-purpose coding hosts preserved
        hosts = set(SUPPORTED_HOSTS)
        assert {"claude-code", "codex", "opencode"}.issubset(hosts)

        w = engine.ingest_rule(
            "/ops/build.md",
            title="UV Test Runner",
            trigger_condition="Running pytest locally",
            action="Use uv run pytest -q",
            verification_result="Passed",
            user_id="moat",
            repo_id="core",
            anchors=[CodeAnchor(file_path="pyproject.toml")],
        )
        assert w["accepted"] is True
        amb = engine.ambient_context(
            "pytest locally",
            active_files=["pyproject.toml"],
            user_id="moat",
            repo_id="core",
            profile="coding",
        )
        assert amb["llm_calls"] == 0 and not amb["empty_recall"]
        assert set(engine.store.table_names()) == EXPECTED_ALL_TABLES
    finally:
        engine.close()
