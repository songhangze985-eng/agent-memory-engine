"""Hardening tests: legacy v1->6+1 migration idempotency & multi-connection atomic revisions."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor

from agentmem_core.migration import migrate_v1_to_raw_first
from agentmem_core.store import Store


def test_legacy_database_migrates_cleanly_to_6_plus_1(tmp_path):
    legacy_path = tmp_path / "legacy_v1.db"
    target_path = tmp_path / "migrated_6plus1.db"
    with sqlite3.connect(legacy_path) as legacy:
        legacy.executescript("""
            CREATE TABLE raw_turns(
                turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL, agent_id TEXT NOT NULL, session_id TEXT NOT NULL,
                role TEXT NOT NULL, text TEXT NOT NULL, event_ts REAL NOT NULL, ingest_ts REAL NOT NULL,
                extraction_state TEXT NOT NULL DEFAULT 'done'
            );
            INSERT INTO raw_turns(user_id, agent_id, session_id, role, text, event_ts, ingest_ts)
            VALUES('default', 'default', 's1', 'user', 'legacy dialogue about Atlas', 10, 10);
            CREATE TABLE facts(
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, agent_id TEXT NOT NULL, session_id TEXT NOT NULL,
                plain TEXT NOT NULL, memory_type TEXT NOT NULL DEFAULT 'fact',
                epistemic_scope TEXT NOT NULL DEFAULT 'world', status TEXT NOT NULL DEFAULT 'active',
                source_turn_ids TEXT NOT NULL DEFAULT '[1]', ingest_time REAL NOT NULL, event_time_start REAL NOT NULL
            );
            INSERT INTO facts(id, user_id, agent_id, session_id, plain, ingest_time, event_time_start)
            VALUES('l1', 'default', 'default', 's1', 'Atlas uses Python v3.12', 10, 10);
        """)
    res = migrate_v1_to_raw_first(legacy_path, target_path)
    assert res["ok"] is True
    assert res["target_schema"] == "raw-first-6+1-tables"
    assert res["turns_migrated"] == 1 and res["facts_migrated"] == 1
    for _ in range(2):
        store = Store(target_path)
        assert store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert store.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert store.schema_version() == 2
        assert tuple(store.conn.execute("SELECT user_id, role, event_ts FROM raw_turns").fetchone()) == ("default", "user", 10.0)
        assert len(store.snapshot()) == 1
        store.close()


def test_two_connections_supersede_atomically(tmp_path):
    db = tmp_path / "revisions.db"
    store = Store(db)
    with store.transaction():
        rec = store.insert_rule(plain="[step 0] initial", title="rev", kind="world", memory_type="fact", epistemic_scope="world", ingest_time=0)
        line = rec["id"]

    def write_rev(index):
        writer = Store(db)
        try:
            with writer.transaction():
                return writer.supersede_fact(line, plain=f"[step {index}] revision {index}", ingest_time=float(index))
        finally:
            writer.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write_rev, [1, 2]))
    assert all(r is not None for r in results)
    chain = store.get_fact_chain(line)
    assert len(chain) == 3
    assert chain[0]["status"] == "superseded"
    store.close()
