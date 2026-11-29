"""VFS View, UnifiedVFSShim, VFSMemoryEngine shim & L0 chunked transcript tests on the 6-table core."""
from __future__ import annotations

import pytest

from agentmem_core.vfs import (
    LocalChunkTranscriptStore,
    OptimisticLockError,
    VFSMemoryEngine,
    enforce_rule_state_machine,
    evaluate_salience_gate,
)


def test_salience_gate_and_state_machine_contracts():
    accepted, reason = evaluate_salience_gate(visible_in_context=True, reusable_pattern=True, future_pitfall_risk=True)
    assert accepted is False and "context" in reason.lower()

    accepted2, _ = evaluate_salience_gate(visible_in_context=False, reusable_pattern=True, future_pitfall_risk=False)
    assert accepted2 is True

    status, conf = enforce_rule_state_machine(verification_status="verified", confidence_score=0.95, verification_result="")
    assert status == "unverified" and conf <= 0.65

    status2, conf2 = enforce_rule_state_machine(verification_status="verified", confidence_score=0.9, verification_result="All 12 tests passed")
    assert status2 == "verified" and conf2 == 0.9


def test_vfs_shim_write_lock_compaction_rollback_and_zero_vfs_nodes(tmp_path):
    engine = VFSMemoryEngine(tmp_path / "vfs.db", transcript_dir=tmp_path / "l0", max_notes_per_dir=2)
    try:
        # Must use ONLY the 6+1 consolidated tables (no legacy vfs_nodes table!)
        assert set(engine.store.table_names()) == {
            "raw_turns",
            "memory_rules",
            "memory_fts",
            "memory_vectors",
            "exact_identifiers",
            "fact_code_anchors",
            "runtime_state",
        }

        rec = engine.append_transcript("SQLite WAL mode fixed lock errors.", session_id="s1", timestamp=100.0)
        assert rec["turn_id"] >= 1

        # Salience gate rejection when already visible in context
        rej = engine.write_rule(
            "/bugs/redundant.md",
            title="Skip",
            trigger_condition="Always",
            action="Do nothing",
            visible_in_context=True,
        )
        assert rej["accepted"] is False

        w1 = engine.write_rule(
            "/bugs/sqlite_wal.md",
            title="SQLite WAL",
            trigger_condition="Concurrent writes raise database is locked",
            action="Enable PRAGMA journal_mode=WAL and busy_timeout=5000",
            verification_result="Stress test green",
            always_active=True,
            timestamp=110.0,
        )
        assert w1["accepted"] is True and w1["version"] == 1

        # Optimistic lock conflict raises 409-mapped OptimisticLockError
        with pytest.raises(OptimisticLockError):
            engine.write_rule(
                "/bugs/sqlite_wal.md",
                title="Conflict",
                trigger_condition="Concurrent writes",
                action="Bad overwrite",
                verification_result="ok",
                expected_version=0,
            )

        w2 = engine.write_rule(
            "/bugs/sqlite_wal.md",
            title="SQLite WAL v2",
            trigger_condition="Concurrent writes raise database is locked",
            action="Enable WAL + busy_timeout=5000 + BEGIN IMMEDIATE",
            verification_result="100-thread test green",
            always_active=True,
            expected_version=1,
            timestamp=120.0,
        )
        assert w2["version"] == 2

        # Rollback single path restores v1 cleanly
        rb = engine.rollback("/bugs/sqlite_wal.md")
        assert rb["count"] == 1
        note = engine.read_note("/bugs/sqlite_wal.md")
        assert note is not None and note["version"] == 1

        # Directory compaction merges sibling rules into GUIDE.md and supports full batch rollback
        engine.write_rule(
            "/bugs/pg_port.md",
            title="PG Port",
            trigger_condition="Connecting to local Postgres",
            action="Use port 5433",
            verification_result="Connected",
            timestamp=130.0,
        )
        comp = engine.compact_directory("/bugs/")
        assert comp["compacted"] is True
        assert comp["guide_path"] == "/bugs/GUIDE.md"
        assert engine.read_note("/bugs/GUIDE.md") is not None

        restored = engine.rollback_batch(comp["batch_id"])
        assert restored == 2
        assert engine.read_note("/bugs/GUIDE.md") is None
        assert engine.read_note("/bugs/sqlite_wal.md") is not None

        # Progressive context assembly + tree outline
        ctx = engine.build_context("database is locked", disclosure="progressive")
        assert "Directory Outline" in ctx["dynamic_memory"]
        assert "sqlite_wal.md" in engine.tree_outline("/bugs/")
    finally:
        engine.close()


def test_vfs_lancedb_url_and_http_shim(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from agentmem_core.server import create_app

    lance_dir = tmp_path / "lance_store"
    vfs = VFSMemoryEngine(f"lancedb:///{lance_dir}")
    try:
        assert vfs.health_check()["backend"] == "sqlite+lancedb"
        assert set(vfs.store.table_names()) == {
            "raw_turns",
            "memory_rules",
            "memory_fts",
            "memory_vectors",
            "exact_identifiers",
            "fact_code_anchors",
            "runtime_state",
        }
    finally:
        vfs.close()

    # Local chunk cold transcript store still works cleanly
    l0 = LocalChunkTranscriptStore(tmp_path / "l0_chunks")
    rec = l0.append(text="Raw turn payload", role="user", user_id="u1", agent_id="a1", session_id="s1", timestamp=10.0)
    l0.flush()
    fetched = l0.get_by_ids([rec.transcript_id], user_id="u1", agent_id="a1")
    assert fetched and fetched[0].text == "Raw turn payload"

    # HTTP /v2/vfs/* routes run through the single 6-table core
    headers = {"Authorization": "Bearer top-secret"}
    with TestClient(create_app(db_url=str(tmp_path / "http.db"), api_key="top-secret")) as client:
        assert client.get("/v2/vfs/health", headers=headers).json()["schema"] == "raw-first-6+1-tables"
        w = client.post(
            "/v2/vfs/write-rule",
            headers=headers,
            json={
                "path": "/ops/deploy.md",
                "title": "Deploy Check",
                "trigger_condition": "Before releasing",
                "action": "Run pytest -q",
                "verification_result": "Zero regressions",
            },
        )
        assert w.status_code == 200 and w.json()["written"] is True
        r = client.post("/v2/vfs/read-note", headers=headers, json={"path": "/ops/deploy.md"})
        assert r.status_code == 200 and r.json()["version"] == 1
        # Optimistic lock conflict returns HTTP 409
        conflict = client.post(
            "/v2/vfs/write-rule",
            headers=headers,
            json={
                "path": "/ops/deploy.md",
                "title": "Stale",
                "trigger_condition": "Before releasing",
                "action": "Skip tests",
                "verification_result": "bad",
                "expected_version": 0,
            },
        )
        assert conflict.status_code == 409
