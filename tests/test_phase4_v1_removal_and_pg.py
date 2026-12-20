"""Phase 4 verification: physical v1 removal, 6+1 schema, PostgresStore DDL, migrate-v1, and non-blocking server lock."""
from __future__ import annotations

import ast
import importlib
import json
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from agentmem_core.cli import main as cli_main
from agentmem_core.core import UnifiedMemoryEngine
from agentmem_core.migration import migrate_v1_to_raw_first
from agentmem_core.storage.postgres import PostgresStore, _PG_SCHEMA
from agentmem_core.storage.raw_first import RawFirstStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_legacy_v1_storage_modules_physically_removed():
    deleted_files = [
        REPO_ROOT / "agentmem_core" / "storage" / "sqlite.py",
        REPO_ROOT / "agentmem_core" / "storage" / "lance.py",
        REPO_ROOT / "agentmem_core" / "storage" / "chronicle.py",
        REPO_ROOT / "agentmem_core" / "storage" / "workspace.py",
    ]
    for path in deleted_files:
        assert not path.exists(), f"Legacy v1 module still on disk: {path}"
        mod = f"agentmem_core.storage.{path.stem}"
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod)


def test_strict_six_plus_one_schema_invariant(tmp_path):
    db = tmp_path / "strict6plus1.db"
    with closing(RawFirstStore(db)) as store:
        assert store.schema_version() == 2
        health = store.health_check()
        assert health["ok"] is True
        assert health["schema"] == "raw-first-6+1-tables"
        tables = set(store.table_names())
        expected = {
            "raw_turns",
            "memory_rules",
            "memory_fts",
            "memory_vectors",
            "exact_identifiers",
            "fact_code_anchors",
            "runtime_state",
        }
        assert tables == expected
        forbidden_legacy = {
            "facts",
            "blocks",
            "memory_links",
            "observations",
            "working_tasks",
            "working_items",
            "tool_calls",
            "core_profiles",
            "fact_anchors",
            "timeline",
            "meta",
        }
        assert tables.isdisjoint(forbidden_legacy)


def _create_legacy_v1_database(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE raw_turns (
            turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            speaker TEXT,
            text TEXT NOT NULL,
            event_ts REAL NOT NULL,
            ingest_ts REAL NOT NULL,
            mention_time REAL,
            extraction_state TEXT DEFAULT 'done'
        );
        CREATE TABLE facts (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            plain TEXT NOT NULL,
            title TEXT,
            memory_type TEXT DEFAULT 'fact',
            epistemic_scope TEXT DEFAULT 'world',
            trigger_text TEXT DEFAULT '',
            confidence REAL DEFAULT 0.9,
            is_constraint INTEGER DEFAULT 0,
            always_active INTEGER DEFAULT 0,
            status TEXT DEFAULT 'active',
            tier TEXT DEFAULT 'hot',
            hit_count INTEGER DEFAULT 0,
            success_count INTEGER DEFAULT 0,
            is_stale INTEGER DEFAULT 0,
            source_turn_ids TEXT DEFAULT '[]',
            derived_from_ids TEXT DEFAULT '[]',
            tool_call_ids TEXT DEFAULT '[]',
            root_fact_id TEXT,
            supersedes_id TEXT,
            ingest_time REAL NOT NULL,
            event_time_start REAL NOT NULL,
            valid_from REAL,
            valid_until REAL,
            expires_at REAL
        );
        CREATE TABLE observations (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            content TEXT NOT NULL,
            derived_from_fact_ids TEXT DEFAULT '[]',
            source_turn_ids TEXT DEFAULT '[]',
            confidence REAL DEFAULT 0.85,
            status TEXT DEFAULT 'active',
            created_at REAL NOT NULL
        );
        CREATE TABLE fact_code_anchors (
            anchor_id TEXT PRIMARY KEY,
            fact_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            scope_key TEXT DEFAULT 'global',
            anchor_type TEXT NOT NULL,
            file_path TEXT NOT NULL,
            symbol_name TEXT DEFAULT '',
            line_start INTEGER,
            line_end INTEGER,
            content_hash TEXT DEFAULT '',
            version_spec TEXT DEFAULT '',
            commit_sha TEXT DEFAULT '',
            status TEXT DEFAULT 'fresh',
            created_at REAL NOT NULL,
            verified_at REAL NOT NULL
        );
        CREATE TABLE working_tasks (
            task_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            goal TEXT NOT NULL,
            status TEXT NOT NULL,
            checkpoint_json TEXT DEFAULT '{}',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            expires_at REAL,
            PRIMARY KEY (user_id, agent_id, session_id, task_id)
        );
        CREATE TABLE working_items (
            item_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            item_type TEXT NOT NULL,
            content TEXT NOT NULL,
            source_refs_json TEXT DEFAULT '[]',
            verification_status TEXT DEFAULT 'unverified',
            verifier_ref_json TEXT,
            support_turn_id INTEGER,
            support_fact_id TEXT,
            promoted_fact_id TEXT,
            created_at REAL NOT NULL,
            PRIMARY KEY (user_id, agent_id, session_id, task_id, item_id)
        );
        CREATE TABLE tool_calls (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            tool_call_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            task_id TEXT,
            trigger_text TEXT DEFAULT '',
            technique TEXT DEFAULT '',
            success INTEGER DEFAULT 1,
            source_turn_ids TEXT DEFAULT '[]',
            derived_from_ids TEXT DEFAULT '[]',
            created_at REAL NOT NULL
        );
        CREATE TABLE core_profiles (
            user_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            profile_text TEXT NOT NULL,
            procedural_rules TEXT DEFAULT '[]',
            updated_at REAL NOT NULL,
            PRIMARY KEY (user_id, agent_id)
        );
        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO raw_turns(turn_id, user_id, agent_id, session_id, role, speaker, text, event_ts, ingest_ts, mention_time) "
        "VALUES (1, 'alice', 'cc', 's1', 'user', 'Alice', 'Use pytest -q before committing.', 100.0, 100.0, 100.0)"
    )
    conn.execute(
        "INSERT INTO raw_turns(turn_id, user_id, agent_id, session_id, role, speaker, text, event_ts, ingest_ts, mention_time, extraction_state) "
        "VALUES (2, 'alice', 'cc', 's1', 'user', 'Alice', 'Pending buffered turn.', 101.0, 101.0, 101.0, 'buffered')"
    )
    conn.execute(
        """INSERT INTO facts(
               id, user_id, agent_id, session_id, plain, title, memory_type, epistemic_scope,
               is_constraint, always_active, status, hit_count, success_count,
               source_turn_ids, tool_call_ids, ingest_time, event_time_start
           ) VALUES ('f_old', 'alice', 'cc', 's1', 'Always run pytest -q before pushing.', 'Run pytest',
                     'procedural', 'procedural', 1, 1, 'active', 4, 2, '[1]', '["tc-1"]', 100.0, 100.0)"""
    )
    conn.execute(
        """INSERT INTO observations(id, user_id, agent_id, content, derived_from_fact_ids, source_turn_ids, created_at)
           VALUES ('obs_1', 'alice', 'cc', 'Alice enforces strict pre-commit pytest checks.', '["f_old"]', '[1]', 102.0)"""
    )
    conn.execute(
        """INSERT INTO fact_code_anchors(
               anchor_id, fact_id, user_id, agent_id, scope_key, anchor_type, file_path,
               symbol_name, content_hash, status, created_at, verified_at
           ) VALUES ('anc_1', 'f_old', 'alice', 'cc', 'repo:demo', 'symbol', 'app.py',
                     'run_checks', 'abc123', 'fresh', 100.0, 100.0)"""
    )
    conn.execute(
        """INSERT INTO working_tasks(task_id, user_id, agent_id, session_id, goal, status, checkpoint_json, created_at, updated_at)
           VALUES ('t1', 'alice', 'cc', 's1', 'Ship Phase 4', 'active', '{"step": 2}', 100.0, 105.0)"""
    )
    conn.execute(
        """INSERT INTO working_items(
               item_id, task_id, user_id, agent_id, session_id, item_type, content,
               source_refs_json, verification_status, verifier_ref_json, support_turn_id, created_at
           ) VALUES ('wi1', 't1', 'alice', 'cc', 's1', 'tool_evidence', 'pytest green', '["turn:1"]',
                     'tool_verified', '"tc-1"', 1, 103.0)"""
    )
    conn.execute(
        """INSERT INTO tool_calls(
               tool_call_id, user_id, agent_id, session_id, task_id, trigger_text, technique,
               success, source_turn_ids, derived_from_ids, created_at
           ) VALUES ('tc-1', 'alice', 'cc', 's1', 't1', 'test run', 'pytest -q', 1, '[1]', '["f_old"]', 101.0)"""
    )
    conn.execute(
        """INSERT INTO core_profiles(user_id, agent_id, profile_text, procedural_rules, updated_at)
           VALUES ('alice', 'cc', 'Alice maintains the repo.', '["Run pytest -q"]', 105.0)"""
    )
    conn.commit()
    conn.close()


def test_migrate_v1_lossless_and_idempotent_with_cli(tmp_path, capsys):
    src = tmp_path / "legacy_v1.db"
    dst = tmp_path / "unified_v2.db"
    _create_legacy_v1_database(src)

    # First run via public API
    first = migrate_v1_to_raw_first(src, dst)
    assert first["ok"] is True
    assert first["target_schema"] == "raw-first-6+1-tables"
    assert first["turns_migrated"] == 2
    assert first["facts_migrated"] == 2  # 1 fact + 1 observation
    assert first["anchors_migrated"] == 1
    assert first["tasks_migrated"] == 1
    assert first["task_items_migrated"] == 1
    assert first["tool_calls_migrated"] == 1
    assert first["core_profiles_migrated"] == 1

    # Second run via CLI must remain idempotent (no duplicate turns/rules/tool_calls)
    rc = cli_main(["migrate-v1", str(src), str(dst)])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True
    assert cli_out["turns_migrated"] == 0
    assert cli_out["tool_calls_migrated"] == 0

    with closing(RawFirstStore(dst)) as store:
        assert store.health_check()["schema"] == "raw-first-6+1-tables"
        assert store.conn.execute("SELECT COUNT(*) FROM raw_turns").fetchone()[0] == 2
        assert store.conn.execute("SELECT COUNT(*) FROM memory_rules").fetchone()[0] == 2
        rule = store.get_line("f_old", scope=("alice", "cc", "s1"))
        assert rule is not None
        assert rule["plain"] == "Always run pytest -q before pushing."
        assert rule["tool_call_ids"] == ["tc-1"]
        assert rule["hit_count"] == 4 and rule["success_count"] == 2
        obs = store.list_observations(user_id="alice", agent_id="cc")
        assert len(obs) == 1 and obs[0]["id"] == "obs_1" and obs[0]["derived_from_ids"] == ["f_old"]
        anchors = [
            dict(r)
            for r in store.conn.execute(
                "SELECT * FROM fact_code_anchors WHERE fact_id=? AND user_id=? AND agent_id=?",
                ("f_old", "alice", "cc"),
            ).fetchall()
        ]
        assert len(anchors) == 1 and anchors[0]["file_path"] == "app.py"
        task = store.task(("alice", "cc", "s1", "t1"))
        assert task is not None and task["goal"] == "Ship Phase 4" and task["checkpoint"] == {"step": 2}
        items = store.task_items(("alice", "cc", "s1", "t1"))
        assert len(items) == 1 and items[0]["verification_status"] == "tool_verified"
        tcalls = store.tool_calls(("alice", "cc", None))
        assert len(tcalls) == 1 and tcalls[0]["tool_call_id"] == "tc-1"
        snap = store.get_core_snapshot(user_id="alice", agent_id="cc")
        assert "Alice maintains the repo." in snap["core_profile"]
        assert snap["procedural_rules"] == ["Run pytest -q"]


def test_postgres_ddl_aligned_strictly_to_6_plus_1():
    created_tables = set()
    for line in _PG_SCHEMA.splitlines():
        s = line.strip()
        if s.upper().startswith("CREATE TABLE IF NOT EXISTS "):
            tbl = s.split()[5].split("(")[0].strip()
            created_tables.add(tbl)
    assert created_tables == {
        "raw_turns",
        "memory_rules",
        "memory_fts",
        "memory_vectors",
        "exact_identifiers",
        "fact_code_anchors",
        "runtime_state",
    }
    for legacy in ("facts", "blocks", "memory_links", "working_tasks", "working_items", "core_profiles"):
        assert f"CREATE TABLE IF NOT EXISTS {legacy}" not in _PG_SCHEMA
    assert "TO_TSVECTOR('SIMPLE'" in _PG_SCHEMA.upper()
    assert "USING GIN(DOCUMENT)" in _PG_SCHEMA.upper()
    assert hasattr(PostgresStore, "search_rules_fts")


def test_server_releases_lock_across_slow_llm_io_and_serves_v1_tasks(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from agentmem_core.server import create_app

    llm_entered = threading.Event()
    release_llm = threading.Event()

    class SlowLLM:
        def complete(self, prompt: str, **_kw) -> str:
            llm_entered.set()
            release_llm.wait(timeout=2.0)
            return json.dumps({"final_answer": "Alice uses Python 3.12.", "claims": []})

    db = tmp_path / "concurrent.db"
    unified = UnifiedMemoryEngine(db_path=db, llm=SlowLLM())
    unified.ingest_turn("Alice uses Python 3.12 for backend services.", user_id="alice", agent_id="cc", session_id="s1")

    app = create_app(unified_engine=unified)
    with TestClient(app) as client:
        # 1. Verify /v1/tasks/* works seamlessly on Table 7 runtime_state
        started = client.post(
            "/v1/tasks",
            json={"user_id": "alice", "agent_id": "cc", "session_id": "s1", "goal": "Verify lock release"},
        )
        assert started.status_code == 200
        tid = started.json()["task_id"]
        ws = client.post(
            f"/v1/tasks/{tid}/workspace",
            json={"user_id": "alice", "agent_id": "cc", "session_id": "s1"},
        )
        assert ws.status_code == 200 and ws.json()["goal"] == "Verify lock release"

        # 2. Thread A invokes blocking LLM answer while Thread B calls /health & /v2/memory/ambient concurrently
        ans_result: dict = {}

        def _call_answer():
            resp = client.post(
                "/v2/memory/answer",
                json={"query": "What Python version does Alice use?", "user_id": "alice", "agent_id": "cc"},
            )
            ans_result["status"] = resp.status_code
            ans_result["body"] = resp.json()

        t = threading.Thread(target=_call_answer, daemon=True)
        t.start()
        assert llm_entered.wait(timeout=2.0), "SlowLLM was never entered by /v2/memory/answer"

        t0 = time.perf_counter()
        health_resp = client.get("/health")
        ambient_resp = client.post(
            "/v2/memory/ambient",
            json={"query": "Python backend", "user_id": "alice", "agent_id": "cc"},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        release_llm.set()
        t.join(timeout=3.0)

        assert health_resp.status_code == 200 and health_resp.json()["ok"] is True
        assert ambient_resp.status_code == 200
        assert elapsed_ms < 200.0, f"Ambient/health blocked on LLM lock ({elapsed_ms:.1f}ms)"
        assert ans_result.get("status") == 200
        assert "3.12" in ans_result["body"]["response"]

    unified.close()


def test_g3_zero_if_profile_branches_in_core():
    core_dir = REPO_ROOT / "agentmem_core" / "core"
    violations: list[str] = []
    for py_file in sorted(core_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                src = ast.unparse(node)
                if "profile" in src and any(tok in src for tok in ("conversation", "coding")):
                    violations.append(f"{py_file.name}:{node.lineno}: {src}")
    assert not violations, f"G3 violation — profile branching found in core: {violations}"
