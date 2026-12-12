"""Consolidated 6+1 table Raw-First storage engine (SQLite + LanceDB + PostgreSQL).

Schema (6 core memory tables + 1 lightweight system runtime table):
  1. raw_turns         — verbatim conversational log + lightweight slot supersede & metadata
  2. memory_rules      — high-signal procedural rules, distilled beliefs/observations & inline rollback snapshots
  3. memory_fts        — single unified FTS5 lexical index covering both raw_turns and memory_rules
  4. memory_vectors    — single unified vector index covering both raw_turns and memory_rules
  5. exact_identifiers — deterministic exact code symbols, 8-type versions & entity keys
  6. fact_code_anchors — C1 fact-to-code anchors for drift/staleness detection
  7. runtime_state     — lightweight system table (C2 signal queues, G4 write-limiter, cross-agent sharing, TaskWorkspace, schema metadata)
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np

from agentmem_core.chrono import resolve_temporal_spans
from agentmem_core.embeddings import encode_query_vector, is_neural_embedder, resolve_embedder
from agentmem_core.identifiers import extract_identifiers
from agentmem_core.linguistics import index_text, stem_features
from agentmem_core.storage.workspace_state import WorkspaceStateMixin
from agentmem_core.textutil import (
    estimate_tokens,
    step_ids_in,
    strip_step_tags,
    tokenize_for_fts,
)
from agentmem_core.vector import HashedTfidfEmbedder

FTS_TOKENIZER = "unicode61 tokenchars '._-/@#+:'"
_TURN_FTS_STOP = frozenset(
    "a an the is are was were be been being have has had do does did will would could should "
    "to of in for on with at by from it its this that these those "
    "i me my we us our you your he him his she her they them their "
    "what which who whom whose".split()
)
_GENERIC_SPEAKERS = frozenset({"user", "assistant", "system", "agent", "tool", ""})

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_turns (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'default',
    agent_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL DEFAULT 'default',
    role TEXT NOT NULL DEFAULT 'user',
    speaker TEXT,
    text TEXT NOT NULL,
    step_tag INTEGER,
    event_ts REAL NOT NULL,
    ingest_ts REAL NOT NULL,
    mention_time REAL,
    occurrence_start REAL,
    occurrence_end REAL,
    token_count INTEGER NOT NULL DEFAULT 0,
    scope_key TEXT NOT NULL DEFAULT 'global',
    override_key TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    valid_from REAL,
    valid_until REAL,
    expires_at REAL,
    slot_key TEXT,
    slot_value TEXT,
    superseded_by INTEGER,
    content_hash TEXT NOT NULL DEFAULT '',
    idempotency_key TEXT,
    is_taboo INTEGER NOT NULL DEFAULT 0,
    is_constraint INTEGER NOT NULL DEFAULT 0,
    preference_json TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_rt_scope_session ON raw_turns(user_id, agent_id, session_id, turn_id);
CREATE INDEX IF NOT EXISTS idx_rt_event_ts ON raw_turns(user_id, agent_id, event_ts);
CREATE INDEX IF NOT EXISTS idx_rt_hash ON raw_turns(user_id, agent_id, session_id, content_hash);
CREATE INDEX IF NOT EXISTS idx_rt_idem ON raw_turns(user_id, agent_id, idempotency_key);
CREATE INDEX IF NOT EXISTS idx_rt_slot ON raw_turns(user_id, agent_id, slot_key, status);
CREATE INDEX IF NOT EXISTS idx_rt_slot_scope ON raw_turns(user_id, agent_id, scope_key, slot_key, status);

CREATE TABLE IF NOT EXISTS memory_rules (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'default',
    agent_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL DEFAULT 'default',
    kind TEXT NOT NULL DEFAULT 'rule',
    memory_type TEXT NOT NULL DEFAULT 'procedural',
    epistemic_scope TEXT NOT NULL DEFAULT 'procedural',
    scope_key TEXT NOT NULL DEFAULT 'global',
    override_key TEXT NOT NULL DEFAULT '',
    vfs_path TEXT,
    parent_path TEXT,
    title TEXT NOT NULL DEFAULT '',
    plain TEXT NOT NULL DEFAULT '',
    index_summary TEXT NOT NULL DEFAULT '',
    trigger_text TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.85,
    verification_status TEXT NOT NULL DEFAULT 'verified',
    salience_tag TEXT NOT NULL DEFAULT 'core_rule',
    always_active INTEGER NOT NULL DEFAULT 0,
    staleness_status TEXT NOT NULL DEFAULT 'fresh',
    stale_reason TEXT NOT NULL DEFAULT '',
    stale_detected_at REAL,
    version INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'active',
    batch_id TEXT,
    snapshot_of TEXT,
    source_turn_ids TEXT NOT NULL DEFAULT '[]',
    derived_from_ids TEXT NOT NULL DEFAULT '[]',
    source_transcript_ids TEXT NOT NULL DEFAULT '[]',
    tool_call_ids TEXT NOT NULL DEFAULT '[]',
    event_time_start REAL NOT NULL DEFAULT 0,
    ingest_time REAL NOT NULL DEFAULT 0,
    mention_time REAL NOT NULL DEFAULT 0,
    valid_from REAL,
    valid_until REAL,
    expires_at REAL,
    occurrence_start REAL,
    occurrence_end REAL,
    is_constraint INTEGER NOT NULL DEFAULT 0,
    is_stale INTEGER NOT NULL DEFAULT 0,
    tier TEXT NOT NULL DEFAULT 'hot',
    hit_count INTEGER NOT NULL DEFAULT 0,
    success_count INTEGER NOT NULL DEFAULT 0,
    mention_count INTEGER NOT NULL DEFAULT 1,
    root_fact_id TEXT,
    supersedes_id TEXT,
    superseded_by TEXT,
    created_at REAL NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_mr_scope_status ON memory_rules(user_id, agent_id, status);
CREATE INDEX IF NOT EXISTS idx_mr_scope_path ON memory_rules(user_id, agent_id, vfs_path);
CREATE INDEX IF NOT EXISTS idx_mr_scope_parent ON memory_rules(user_id, agent_id, parent_path);
CREATE INDEX IF NOT EXISTS idx_mr_scope_key ON memory_rules(user_id, agent_id, scope_key);
CREATE INDEX IF NOT EXISTS idx_mr_preload ON memory_rules(user_id, agent_id, status, always_active);
CREATE INDEX IF NOT EXISTS idx_mr_stale ON memory_rules(user_id, agent_id, staleness_status);
CREATE INDEX IF NOT EXISTS idx_mr_batch ON memory_rules(user_id, agent_id, batch_id);
CREATE INDEX IF NOT EXISTS idx_mr_snap_of ON memory_rules(user_id, agent_id, snapshot_of);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    doc_id UNINDEXED,
    doc_type UNINDEXED,
    user_id UNINDEXED,
    agent_id UNINDEXED,
    fts_tokens,
    tokenize="__FTS_TOKENIZER__"
);

CREATE TABLE IF NOT EXISTS memory_vectors (
    doc_id TEXT PRIMARY KEY,
    doc_type TEXT NOT NULL,
    user_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT 'default',
    scope_key TEXT NOT NULL DEFAULT 'global',
    occurrence_start REAL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    model_name TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_mv_scope ON memory_vectors(user_id, agent_id, doc_type, session_id);

CREATE TABLE IF NOT EXISTS exact_identifiers (
    memory_id TEXT NOT NULL,
    ident TEXT NOT NULL,
    ident_norm TEXT NOT NULL,
    ident_type TEXT NOT NULL,
    UNIQUE(memory_id, ident_norm)
);
CREATE INDEX IF NOT EXISTS idx_ei_norm ON exact_identifiers(ident_norm);
CREATE INDEX IF NOT EXISTS idx_ei_mem ON exact_identifiers(memory_id);

CREATE TABLE IF NOT EXISTS fact_code_anchors (
    anchor_id TEXT PRIMARY KEY,
    fact_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    scope_key TEXT NOT NULL DEFAULT 'global',
    anchor_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    symbol_name TEXT NOT NULL DEFAULT '',
    line_start INTEGER,
    line_end INTEGER,
    content_hash TEXT NOT NULL DEFAULT '',
    version_spec TEXT NOT NULL DEFAULT '',
    commit_sha TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'fresh',
    created_at DOUBLE PRECISION NOT NULL,
    verified_at DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fca_fact ON fact_code_anchors(fact_id);
CREATE INDEX IF NOT EXISTS idx_fca_file ON fact_code_anchors(user_id, agent_id, file_path);
CREATE INDEX IF NOT EXISTS idx_fca_symbol ON fact_code_anchors(user_id, agent_id, symbol_name);

CREATE TABLE IF NOT EXISTS runtime_state (
    namespace TEXT NOT NULL,
    state_key TEXT NOT NULL,
    user_id TEXT NOT NULL DEFAULT 'default',
    agent_id TEXT NOT NULL DEFAULT 'default',
    scope_key TEXT NOT NULL DEFAULT 'global',
    payload_json TEXT NOT NULL DEFAULT '{}',
    expires_at REAL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (namespace, state_key, user_id, agent_id, scope_key)
);
CREATE INDEX IF NOT EXISTS idx_rs_ns_scope ON runtime_state(namespace, user_id, agent_id, scope_key);
CREATE INDEX IF NOT EXISTS idx_rs_exp ON runtime_state(expires_at);
""".replace("__FTS_TOKENIZER__", FTS_TOKENIZER)

SCHEMA_VERSION = 2


def _normalize_agent_ids(agent_id: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(agent_id, (tuple, list, set)):
        vals = tuple(dict.fromkeys(str(a) for a in agent_id if str(a)))
        return vals or ("default",)
    return (str(agent_id or "default"),)


def _agent_sql(agent_id: str | tuple[str, ...] | list[str], prefix: str = "") -> tuple[str, tuple[str, ...]]:
    aids = _normalize_agent_ids(agent_id)
    if len(aids) == 1:
        return f"{prefix}agent_id=?", aids
    ph = ",".join("?" for _ in aids)
    return f"{prefix}agent_id IN ({ph})", aids


def _scope_sql(
    user_id: str,
    agent_id: str | tuple[str, ...] | list[str],
    session_id: str | None,
    prefix: str = "",
) -> tuple[str, tuple]:
    a_clause, a_args = _agent_sql(agent_id, prefix)
    if session_id is not None:
        return f"{prefix}user_id=? AND {a_clause} AND {prefix}session_id=?", (user_id, *a_args, session_id)
    return f"{prefix}user_id=? AND {a_clause}", (user_id, *a_args)


def _decode_json_list(val: Any) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str) and val:
        try:
            out = json.loads(val)
            return out if isinstance(out, list) else []
        except Exception:
            return []
    return []


def _hydrate_rule(row: sqlite3.Row | dict) -> dict[str, Any]:
    d = dict(row)
    turns = [int(t) for t in _decode_json_list(d.get("source_turn_ids"))]
    derived = _decode_json_list(d.get("derived_from_ids"))
    tids = _decode_json_list(d.get("source_transcript_ids"))
    d["fact_id"] = d["id"]
    d["text"] = d.get("plain") or ""
    d["active"] = d.get("status") == "active"
    d["isolated"] = False
    d["origin_turn"] = turns[0] if turns else None
    d["always_active"] = bool(d.get("always_active"))
    d["is_constraint"] = bool(d.get("is_constraint"))
    d["is_stale"] = bool(d.get("is_stale")) or d.get("staleness_status") == "stale"
    d["source_turn_ids"] = turns
    d["derived_from_ids"] = derived
    d["source_transcript_ids"] = tids
    d["tool_call_ids"] = _decode_json_list(d.get("tool_call_ids"))
    d.setdefault("source_step_ids", [])
    d.setdefault("zkeys", [])
    d.setdefault("entity_z_keys", [])
    d.setdefault("category_z_keys", [])
    occ = d.get("occurrence_start")
    plain_raw = str(d.get("text") or "")
    norm_base = plain_raw
    if ": " in plain_raw[:40]:
        sp_head, body_tail = plain_raw.split(": ", 1)
        sp_clean = sp_head.strip()
        if sp_clean and sp_clean.casefold() not in {"user", "assistant", "system"}:
            if body_tail.startswith("We "):
                norm_base = f"{sp_clean} and others {body_tail[3:]}"
            elif body_tail.startswith("I "):
                norm_base = f"{sp_clean} {body_tail[2:]}"
    if occ is not None:
        iso_occ = time.strftime("%Y-%m-%d", time.gmtime(float(occ)))
        d.setdefault("normalized_text", f"{norm_base} [occurrence: {iso_occ}] {iso_occ[:7]} {iso_occ[:4]}")
    else:
        d.setdefault("normalized_text", norm_base)
    d["event_time"] = float(d.get("event_time_start") or 0.0)
    d["updated_at"] = float(d.get("updated_at") or d.get("ingest_time") or 0.0)
    d.setdefault("role", "system" if d.get("kind") == "rule" else "user")
    d.setdefault("speaker", d["role"])
    d["revision"] = max(0, int(d.get("version") or 1) - 1)
    d.setdefault("supersedes_id", None)
    plain_txt = d.get("plain") or ""
    d.setdefault("identifiers", {item.ident_norm: item.ident_type for item in extract_identifiers(plain_txt)})
    if "过敏" in plain_txt:
        d.setdefault("attribute", "过敏")
    elif "周会" in plain_txt:
        d.setdefault("attribute", "周会时间")
    elif "预算" in plain_txt:
        d.setdefault("attribute", "预算")
    else:
        d.setdefault("attribute", "")
    d.setdefault("is_taboo", d.get("salience_tag") == "taboo")
    d.setdefault("explicit_preference", None)
    d.setdefault("zone", "INNER")
    return d


class RawFirstStore(WorkspaceStateMixin):
    """Consolidated 6+1 table Raw-First SQLite (+ optional LanceDB vector sidecar) store."""

    CORE_TABLES = frozenset({
        "raw_turns",
        "memory_rules",
        "memory_fts",
        "memory_vectors",
        "exact_identifiers",
        "fact_code_anchors",
    })
    RUNTIME_TABLES = frozenset({"runtime_state"})
    ALL_TABLES = CORE_TABLES | RUNTIME_TABLES

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        embedder=None,
        lance_dir: str | Path | None = None,
        max_vector_cache_mb: float = 128.0,
    ):
        self.path = str(path)
        self.embedder = resolve_embedder(embedder)
        self.fallback_embedder = HashedTfidfEmbedder()
        self.lance_dir = Path(lance_dir) if lance_dir is not None else None
        self._lance_db = None
        self._lance_tables: dict[str, Any] = {}
        self._lance_ann_indexed: set[str] = set()
        self._write_depth = 0
        self._vec_version = 0
        self._rule_seq = 0
        self._max_mat_cache_bytes = max(4 * 1024 * 1024, int(float(max_vector_cache_mb) * 1024 * 1024))
        self._mat_cache_bytes = 0
        # In-memory incremental vector cache keyed by (user_id, agent_id, doc_type, model_name)
        self._vec_mem: dict[tuple[str, str, str, str], dict[str, tuple[str, str, float | None, np.ndarray]]] = {}
        self._vec_loaded: set[tuple[str, str, str, str]] = set()
        self._mat_cache: OrderedDict[
            tuple[str, tuple[str, ...], str, str | None, str],
            tuple[int, list[str], dict[str, str], dict[str, float | None], np.ndarray],
        ] = OrderedDict()

        self.conn = sqlite3.connect(self.path, timeout=5, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.executescript(
                "PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL; "
                "PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;" + _SQLITE_SCHEMA
            )
            cur_ver = int(self.conn.execute("PRAGMA user_version").fetchone()[0])
            existing_rt_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(raw_turns)").fetchall()}
            if "occurrence_end" not in existing_rt_cols:
                self.conn.execute("ALTER TABLE raw_turns ADD COLUMN occurrence_end REAL")
            existing_mr_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(memory_rules)").fetchall()}
            for col_name, col_ddl in (
                ("tier", "TEXT NOT NULL DEFAULT 'hot'"),
                ("hit_count", "INTEGER NOT NULL DEFAULT 0"),
                ("success_count", "INTEGER NOT NULL DEFAULT 0"),
                ("mention_count", "INTEGER NOT NULL DEFAULT 1"),
                ("tool_call_ids", "TEXT NOT NULL DEFAULT '[]'"),
                ("root_fact_id", "TEXT"),
                ("supersedes_id", "TEXT"),
                ("superseded_by", "TEXT"),
            ):
                if col_name not in existing_mr_cols:
                    self.conn.execute(f"ALTER TABLE memory_rules ADD COLUMN {col_name} {col_ddl}")
            if cur_ver < SCHEMA_VERSION:
                self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.conn.commit()
            self._last_data_version = self._read_data_version()
        except BaseException:
            self.conn.close()
            raise

    def _read_data_version(self) -> int:
        row = self.conn.execute("PRAGMA data_version").fetchone()
        return int(row[0]) if row else 0

    def _sync_external_changes(self) -> bool:
        """Detect writes from other OS processes via SQLite ``PRAGMA data_version`` and invalidate stale RAM caches."""
        cur = self._read_data_version()
        if cur != self._last_data_version:
            self._last_data_version = cur
            self.invalidate_vector_cache()
            if self.lance_dir is not None:
                self._reconcile_lance_from_sqlite()
            return True
        return False

    def _reconcile_lance_from_sqlite(self) -> None:
        """Reconcile LanceDB vector sidecar with SQLite ``memory_vectors`` after rollback or external SQLite write."""
        if self.lance_dir is None:
            return
        db = self._get_lance_db()
        if db is None:
            return
        try:
            for tname in list(self._lance_list_table_names(db)):
                if tname.startswith("mem_vecs_"):
                    db.drop_table(tname)
            self._lance_tables.clear()
            self._lance_ann_indexed.clear()
            rows = self.conn.execute(
                "SELECT doc_id, doc_type, user_id, agent_id, session_id, scope_key, occurrence_start, model_name, vec FROM memory_vectors"
            ).fetchall()
            for r in rows:
                blob = bytes(r["vec"]) if isinstance(r["vec"], (bytes, bytearray, memoryview)) else r["vec"]
                vec = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=False) if isinstance(blob, bytes) else np.asarray(blob, dtype=np.float32)
                self._lance_upsert(
                    str(r["doc_id"]),
                    str(r["doc_type"]),
                    user_id=str(r["user_id"]),
                    agent_id=str(r["agent_id"]),
                    session_id=str(r["session_id"]),
                    scope_key=str(r["scope_key"] or ""),
                    occurrence_start=float(r["occurrence_start"]) if r["occurrence_start"] is not None else None,
                    model_name=str(r["model_name"]),
                    vec=vec,
                )
        except Exception:
            pass

    def optimize_index(self, *, include_fts: bool = False) -> list[str]:
        """Build IVF/ANN index on active LanceDB tables when sufficient vectors exist."""
        if self.lance_dir is None:
            return []
        db = self._get_lance_db()
        if db is None:
            return []
        indexed: list[str] = []
        for tname in sorted(self._lance_list_table_names(db)):
            if not tname.startswith("mem_vecs_"):
                continue
            tbl = self._lance_tables.get(tname) or db.open_table(tname)
            self._lance_tables[tname] = tbl
            try:
                if tbl.count_rows() >= 256:
                    try:
                        from lancedb.index import IvfPq

                        tbl.create_index("vector", config=IvfPq(distance_type="cosine"), replace=True)
                    except Exception:
                        tbl.create_index(metric="cosine", index_type="IVF_PQ", replace=True)
                self._lance_ann_indexed.add(tname)
                indexed.append(tname)
            except Exception:
                try:
                    tbl.create_index(metric="cosine", replace=True)
                    self._lance_ann_indexed.add(tname)
                    indexed.append(tname)
                except Exception:
                    pass
        _ = include_fts
        return indexed

    def schema_version(self) -> int:
        row = self.conn.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0

    # ---- Transaction & lifecycle helpers ----

    @contextmanager
    def transaction(self):
        self._write_depth += 1
        try:
            if self.conn.in_transaction:
                self.conn.execute("SAVEPOINT rf_write")
                try:
                    yield
                except BaseException:
                    self.conn.execute("ROLLBACK TO rf_write")
                    self.invalidate_vector_cache()
                    if self.lance_dir is not None:
                        self._reconcile_lance_from_sqlite()
                    raise
                finally:
                    self.conn.execute("RELEASE rf_write")
            else:
                try:
                    with self.conn:
                        self.conn.execute("BEGIN IMMEDIATE")
                        yield
                except BaseException:
                    self.invalidate_vector_cache()
                    if self.lance_dir is not None:
                        self._reconcile_lance_from_sqlite()
                    raise
        finally:
            self._write_depth -= 1

    @contextmanager
    def read_snapshot(self):
        yield

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self._lance_tables.clear()
        self._lance_db = None
        self.conn.close()

    # ---- Optional LanceDB ANN vector sidecar helpers ----

    @staticmethod
    def _lance_escape(val: str) -> str:
        return str(val).replace("'", "''")

    @staticmethod
    def _lance_table_name(model_name: str, dim: int) -> str:
        digest = hashlib.sha256(f"{model_name}:{dim}".encode("utf-8")).hexdigest()[:12]
        return f"mem_vecs_{dim}_{digest}"

    def _get_lance_db(self):
        if self.lance_dir is None:
            return None
        if self._lance_db is not None:
            return self._lance_db
        try:
            import lancedb

            self.lance_dir.mkdir(parents=True, exist_ok=True)
            self._lance_db = lancedb.connect(str(self.lance_dir))
            return self._lance_db
        except Exception:
            return None

    @staticmethod
    def _lance_list_table_names(db) -> set[str]:
        if hasattr(db, "list_tables"):
            resp = db.list_tables()
            names = getattr(resp, "tables", resp)
            return set(names or ())
        return set(db.table_names())

    def _get_lance_table(self, model_name: str, dim: int, *, create_row: dict[str, Any] | None = None):
        db = self._get_lance_db()
        if db is None:
            return None
        tname = self._lance_table_name(model_name, dim)
        if tname in self._lance_tables:
            return self._lance_tables[tname]
        existing = self._lance_list_table_names(db)
        if tname in existing:
            tbl = db.open_table(tname)
            self._lance_tables[tname] = tbl
            return tbl
        if create_row is None:
            return None
        import pyarrow as pa

        schema = pa.schema([
            pa.field("doc_id", pa.string()),
            pa.field("doc_type", pa.string()),
            pa.field("user_id", pa.string()),
            pa.field("agent_id", pa.string()),
            pa.field("session_id", pa.string()),
            pa.field("scope_key", pa.string()),
            pa.field("occurrence_start", pa.float64()),
            pa.field("model_name", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), int(dim))),
        ])
        tbl = db.create_table(tname, data=[create_row], schema=schema)
        self._lance_tables[tname] = tbl
        return tbl

    def _lance_upsert(
        self,
        doc_id: str,
        doc_type: str,
        *,
        user_id: str,
        agent_id: str,
        session_id: str,
        scope_key: str,
        occurrence_start: float | None,
        vec: np.ndarray,
        model_name: str,
    ) -> None:
        if self.lance_dir is None:
            return
        row = {
            "doc_id": doc_id,
            "doc_type": doc_type,
            "user_id": user_id,
            "agent_id": agent_id,
            "session_id": session_id,
            "scope_key": scope_key,
            "occurrence_start": float(occurrence_start) if occurrence_start is not None else float("nan"),
            "model_name": model_name,
            "vector": vec.astype(np.float32, copy=False).tolist(),
        }
        try:
            db = self._get_lance_db()
            if db is None:
                return
            tname = self._lance_table_name(model_name, int(vec.size))
            if tname not in self._lance_tables and tname not in self._lance_list_table_names(db):
                self._get_lance_table(model_name, int(vec.size), create_row=row)
                return
            tbl = self._get_lance_table(model_name, int(vec.size))
            if tbl is None:
                return
            tbl.delete(f"doc_id = '{self._lance_escape(doc_id)}'")
            tbl.add([row])
        except Exception:
            pass

    def _lance_delete(self, doc_id: str) -> None:
        db = self._get_lance_db()
        if db is None:
            return
        pred = f"doc_id = '{self._lance_escape(doc_id)}'"
        try:
            for tname in sorted(self._lance_list_table_names(db)):
                if not tname.startswith("mem_vecs_"):
                    continue
                tbl = self._lance_tables.get(tname) or db.open_table(tname)
                self._lance_tables[tname] = tbl
                tbl.delete(pred)
        except Exception:
            pass

    def _lance_search(
        self,
        q: np.ndarray,
        *,
        doc_type: str,
        user_id: str,
        aids: tuple[str, ...],
        session_id: str | None,
        model_name: str,
        top_n: int,
    ) -> list[tuple[str, float, str, float | None]] | None:
        if any("\x00" in str(v) for v in (user_id, *aids, session_id or "", doc_type, model_name)):
            raise ValueError("tenant identifiers must not contain null bytes")
        if self.lance_dir is None:
            return None
        tbl = self._get_lance_table(model_name, int(q.size))
        if tbl is None:
            return None
        try:
            esc = self._lance_escape
            if len(aids) == 1:
                a_pred = f"agent_id = '{esc(aids[0])}'"
            else:
                a_pred = "agent_id IN (" + ", ".join(f"'{esc(a)}'" for a in aids) + ")"
            clauses = [
                f"user_id = '{esc(user_id)}'",
                a_pred,
                f"doc_type = '{esc(doc_type)}'",
                f"model_name = '{esc(model_name)}'",
            ]
            if session_id is not None:
                clauses.append(f"session_id = '{esc(session_id)}'")
            where_sql = " AND ".join(clauses)
            rows = (
                tbl.search(q.astype(np.float32, copy=False).tolist())
                .metric("cosine")
                .where(where_sql, prefilter=True)
                .limit(int(top_n) + 12)
                .to_list()
            )
            out: list[tuple[str, float, str, float | None]] = []
            for r in rows:
                dist = float(r.get("_distance", 1.0))
                sim = 1.0 - dist
                if sim <= 0.0:
                    continue
                raw_occ = r.get("occurrence_start")
                occ = None if (raw_occ is None or raw_occ != raw_occ) else float(raw_occ)
                out.append((str(r["doc_id"]), sim, str(r.get("scope_key") or f"user:{user_id}"), occ))
            return out
        except Exception:
            return None

    def table_names(self) -> list[str]:
        rows = self.conn.execute(
            """SELECT name FROM sqlite_master
               WHERE type='table'
                 AND name NOT LIKE 'sqlite_%'
                 AND name NOT LIKE 'memory_fts_%'
               ORDER BY name"""
        ).fetchall()
        return [str(r[0]) for r in rows]

    def health_check(self) -> dict[str, Any]:
        ok = self.conn.execute("SELECT 1").fetchone()[0] == 1
        tables = self.table_names()
        lance_tables: list[str] = []
        if self.lance_dir is not None:
            db = self._get_lance_db()
            if db is not None:
                lance_tables = sorted(self._lance_list_table_names(db))
        vec_mode = "numpy"
        if self.lance_dir is not None:
            vec_mode = "lancedb-ann" if self._lance_ann_indexed else "lancedb-arrow"
        return {
            "ok": ok,
            "backend": "sqlite+lancedb" if self.lance_dir is not None else "sqlite",
            "schema": "raw-first-6+1-tables",
            "schema_version": self.schema_version(),
            "core_tables": sorted(self.CORE_TABLES),
            "runtime_tables": sorted(self.RUNTIME_TABLES),
            "tables": tables,
            "vector": vec_mode,
            **({"lance_tables": lance_tables, "ann_indexed": sorted(self._lance_ann_indexed)} if self.lance_dir is not None else {}),
            "journal_mode": self.conn.execute("PRAGMA journal_mode").fetchone()[0],
        }

    # ---- Table 7: runtime_state (lightweight system runtime state) ----

    def get_runtime_state(
        self,
        namespace: str,
        state_key: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        scope_key: str = "global",
        now: float | None = None,
    ) -> dict[str, Any] | None:
        eff_now = time.time() if now is None else float(now)
        row = self.conn.execute(
            """SELECT payload_json, expires_at, updated_at
               FROM runtime_state
               WHERE namespace=? AND state_key=? AND user_id=? AND agent_id=? AND scope_key=?""",
            (namespace, state_key, user_id, agent_id, scope_key),
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] is not None and float(row["expires_at"]) <= eff_now:
            return None
        try:
            data = json.loads(row["payload_json"] or "{}")
            return data if isinstance(data, dict) else {"value": data}
        except Exception:
            return None

    def set_runtime_state(
        self,
        namespace: str,
        state_key: str,
        payload: dict[str, Any],
        *,
        user_id: str = "default",
        agent_id: str = "default",
        scope_key: str = "global",
        expires_at: float | None = None,
        now: float | None = None,
    ) -> None:
        eff_now = time.time() if now is None else float(now)
        raw = json.dumps(payload, ensure_ascii=False, default=str)
        with self.transaction():
            self.conn.execute(
                """INSERT INTO runtime_state(
                       namespace, state_key, user_id, agent_id, scope_key,
                       payload_json, expires_at, updated_at
                   ) VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT (namespace, state_key, user_id, agent_id, scope_key) DO UPDATE SET
                       payload_json=excluded.payload_json,
                       expires_at=excluded.expires_at,
                       updated_at=excluded.updated_at""",
                (namespace, state_key, user_id, agent_id, scope_key, raw, expires_at, eff_now),
            )

    def delete_runtime_state(
        self,
        namespace: str,
        state_key: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        scope_key: str = "global",
    ) -> int:
        with self.transaction():
            cur = self.conn.execute(
                """DELETE FROM runtime_state
                   WHERE namespace=? AND state_key=? AND user_id=? AND agent_id=? AND scope_key=?""",
                (namespace, state_key, user_id, agent_id, scope_key),
            )
            return int(cur.rowcount)

    def list_runtime_state(
        self,
        namespace: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        scope_key: str | None = None,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        eff_now = time.time() if now is None else float(now)
        clauses = ["namespace=?", "(expires_at IS NULL OR expires_at > ?)"]
        params: list[Any] = [namespace, eff_now]
        if user_id is not None:
            clauses.append("user_id=?")
            params.append(user_id)
        if agent_id is not None:
            clauses.append("agent_id=?")
            params.append(agent_id)
        if scope_key is not None:
            clauses.append("scope_key=?")
            params.append(scope_key)
        rows = self.conn.execute(
            f"SELECT * FROM runtime_state WHERE {' AND '.join(clauses)} ORDER BY updated_at ASC",
            tuple(params),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                payload = json.loads(r["payload_json"] or "{}")
            except Exception:
                payload = {}
            out.append({
                "namespace": r["namespace"],
                "state_key": r["state_key"],
                "user_id": r["user_id"],
                "agent_id": r["agent_id"],
                "scope_key": r["scope_key"],
                "payload": payload if isinstance(payload, dict) else {"value": payload},
                "expires_at": r["expires_at"],
                "updated_at": float(r["updated_at"]),
            })
        return out

    def purge_expired_runtime_state(self, *, now: float | None = None) -> int:
        eff_now = time.time() if now is None else float(now)
        with self.transaction():
            cur = self.conn.execute(
                "DELETE FROM runtime_state WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (eff_now,),
            )
            return int(cur.rowcount)

    def distinct_agents_for_user(self, user_id: str = "default", *, scope_key: str | None = None) -> list[str]:
        """Return sorted distinct ``agent_id`` values that have active turns or rules for ``user_id``."""
        agents: set[str] = set()
        if scope_key:
            r1 = self.conn.execute(
                "SELECT DISTINCT agent_id FROM raw_turns WHERE user_id=? AND scope_key=? AND status!='deleted'",
                (user_id, scope_key),
            ).fetchall()
            r2 = self.conn.execute(
                "SELECT DISTINCT agent_id FROM memory_rules WHERE user_id=? AND scope_key=? AND status='active'",
                (user_id, scope_key),
            ).fetchall()
        else:
            r1 = self.conn.execute(
                "SELECT DISTINCT agent_id FROM raw_turns WHERE user_id=? AND status!='deleted'",
                (user_id,),
            ).fetchall()
            r2 = self.conn.execute(
                "SELECT DISTINCT agent_id FROM memory_rules WHERE user_id=? AND status='active'",
                (user_id,),
            ).fetchall()
        for row in (*r1, *r2):
            if row["agent_id"]:
                agents.add(str(row["agent_id"]))
        return sorted(agents)

    # ---- Table 1: raw_turns ----

    def append_turn(
        self,
        text: str,
        timestamp=None,
        *,
        event_ts=None,
        ingest_ts=None,
        scope=("default", "default", "default"),
        role="user",
        user_id=None,
        agent_id=None,
        session_id=None,
        extraction_state="done",
        speaker=None,
        mention_time=None,
    ) -> int:
        _ = extraction_state
        eff_scope = tuple(d if o is None else o for d, o in zip(scope, (user_id, agent_id, session_id)))
        stamp = time.time() if timestamp is None else float(timestamp)
        eff_mention = mention_time if mention_time is not None else (event_ts if event_ts is not None else stamp)
        sp = speaker.strip() if (speaker and speaker.strip().casefold() not in _GENERIC_SPEAKERS) else None
        clean = strip_step_tags(text or "")
        spans = resolve_temporal_spans(clean, eff_mention) if (clean and eff_mention is not None) else ()
        fts_src = index_text(clean, sp, spans) if clean else (text or "")
        with self.transaction():
            return self.append_raw_turn(
                text or "",
                stamp,
                event_ts=event_ts,
                ingest_ts=ingest_ts,
                scope=eff_scope,
                role=role,
                speaker=speaker,
                mention_time=eff_mention,
                scope_key=f"user:{eff_scope[0]}" if eff_scope[0] else "global",
                fts_source=fts_src,
            )

    def append_raw_turn(
        self,
        text: str,
        timestamp=None,
        *,
        event_ts=None,
        ingest_ts=None,
        scope=("default", "default", "default"),
        user_id=None,
        agent_id=None,
        session_id=None,
        role="user",
        speaker=None,
        mention_time=None,
        scope_key="global",
        override_key="",
        status="active",
        valid_from=None,
        expires_at=None,
        occurrence_start=None,
        occurrence_end=None,
        slot_key=None,
        slot_value=None,
        content_hash_val="",
        idempotency_key=None,
        is_taboo_flag=0,
        is_constraint_flag=0,
        preference_json=None,
        metadata=None,
        metadata_json="{}",
        fts_source=None,
    ) -> int:
        eff_scope = (
            scope[0] if user_id is None else user_id,
            scope[1] if agent_id is None else agent_id,
            scope[2] if session_id is None else session_id,
        )
        stamp = time.time() if timestamp is None else float(timestamp)
        steps = step_ids_in(text)
        tokens = estimate_tokens(text)
        eff_event = stamp if event_ts is None else float(event_ts)
        eff_ingest = stamp if ingest_ts is None else float(ingest_ts)
        eff_mention = eff_event if mention_time is None else float(mention_time)
        meta_str = json.dumps(metadata, ensure_ascii=False) if metadata is not None else metadata_json
        cursor = self.conn.execute(
            """INSERT INTO raw_turns(
                   user_id, agent_id, session_id, role, speaker, text, step_tag,
                   event_ts, ingest_ts, mention_time, occurrence_start, occurrence_end, token_count,
                   scope_key, override_key, status, valid_from, valid_until, expires_at,
                   slot_key, slot_value, superseded_by, content_hash, idempotency_key,
                   is_taboo, is_constraint, preference_json, metadata_json
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?,?,?,NULL,?,?,?,?,?,?)""",
            (
                eff_scope[0],
                eff_scope[1],
                eff_scope[2],
                role,
                speaker,
                text,
                steps[0] if steps else None,
                eff_event,
                eff_ingest,
                eff_mention,
                occurrence_start,
                occurrence_end if occurrence_end is not None else occurrence_start,
                tokens,
                scope_key,
                override_key,
                status,
                valid_from,
                expires_at,
                slot_key,
                slot_value,
                content_hash_val,
                idempotency_key,
                int(bool(is_taboo_flag)),
                int(bool(is_constraint_flag)),
                preference_json,
                meta_str,
            ),
        )
        tid = int(cursor.lastrowid)
        if status == "active":
            fts_toks = tokenize_for_fts(fts_source if fts_source is not None else (text or ""))
            self.upsert_fts(f"turn:{tid}", "turn", eff_scope[0], eff_scope[1], fts_toks)
        return tid

    def raw_turns_by_ids(self, turn_ids, *, user_id="default", agent_id="default", session_id=None) -> list[dict]:
        ids = sorted({int(tid) for tid in turn_ids if tid is not None})
        if not ids:
            return []
        where, args = _scope_sql(user_id, agent_id, session_id, "r.")
        ph = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT r.* FROM raw_turns r WHERE {where} AND r.turn_id IN ({ph}) ORDER BY r.turn_id ASC",
            (*args, *ids),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_turn_window(
        self,
        turn_ids,
        window: int = 1,
        user_id: str = "default",
        agent_id: str = "default",
        *,
        by_id: bool = False,
        session_id: str | None = None,
    ) -> list[dict]:
        ids = sorted({int(tid) for tid in turn_ids if tid is not None})
        if not ids:
            return []
        where, args = _scope_sql(user_id, agent_id, session_id, "r.")
        ph = ",".join("?" for _ in ids)
        base_rows = self.conn.execute(
            f"SELECT r.* FROM raw_turns r WHERE {where} AND r.status!='deleted' AND r.turn_id IN ({ph}) ORDER BY r.turn_id",
            (*args, *ids),
        ).fetchall()
        if not base_rows or window <= 0:
            return [dict(r) for r in base_rows]
        by_tid = {int(r["turn_id"]): dict(r) for r in base_rows}
        a_clause, a_args = _agent_sql(agent_id)
        w = int(window)
        for r in base_rows:
            tid = int(r["turn_id"])
            sid = r["session_id"]
            if by_id:
                lo, hi = max(1, tid - w), tid + w
                neighbors = self.conn.execute(
                    f"""SELECT * FROM raw_turns
                        WHERE user_id=? AND {a_clause} AND session_id=? AND status!='deleted'
                          AND turn_id BETWEEN ? AND ?
                        ORDER BY turn_id""",
                    (user_id, *a_args, sid, lo, hi),
                ).fetchall()
            else:
                prev_rows = self.conn.execute(
                    f"""SELECT * FROM raw_turns
                        WHERE user_id=? AND {a_clause} AND session_id=? AND status!='deleted' AND turn_id < ?
                        ORDER BY turn_id DESC LIMIT ?""",
                    (user_id, *a_args, sid, tid, w),
                ).fetchall()
                next_rows = self.conn.execute(
                    f"""SELECT * FROM raw_turns
                        WHERE user_id=? AND {a_clause} AND session_id=? AND status!='deleted' AND turn_id > ?
                        ORDER BY turn_id ASC LIMIT ?""",
                    (user_id, *a_args, sid, tid, w),
                ).fetchall()
                neighbors = [*prev_rows, *next_rows]
            for nb in neighbors:
                by_tid.setdefault(int(nb["turn_id"]), dict(nb))
        return [by_tid[k] for k in sorted(by_tid)]

    fetch_raw_window = get_turn_window

    def inactive_temporary_sources(self, turn_ids, *, scope=("default", "default", None), as_of=None, include_superseded=False) -> set[int]:
        ids = sorted({int(tid) for tid in turn_ids if tid is not None})
        if not ids:
            return set()
        where, args = _scope_sql(scope[0], scope[1], scope[2], "r.")
        ph = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT turn_id, status, valid_from, expires_at FROM raw_turns r WHERE {where} AND r.turn_id IN ({ph})",
            (*args, *ids),
        ).fetchall()
        blocked: set[int] = set()
        for r in rows:
            st = r["status"]
            if st == "deleted" or (not include_superseded and st == "superseded"):
                blocked.add(int(r["turn_id"]))
                continue
            if as_of is not None:
                if r["valid_from"] is not None and float(r["valid_from"]) > float(as_of):
                    blocked.add(int(r["turn_id"]))
                elif r["expires_at"] is not None and float(r["expires_at"]) <= float(as_of):
                    blocked.add(int(r["turn_id"]))
        return blocked

    def session_turns(self, scope, *, limit=None, before=None, **_ignored) -> list[dict]:
        where, args = _scope_sql(scope[0], scope[1], scope[2])
        clauses = [where, "status!='deleted'"]
        params = list(args)
        if before is not None:
            clauses.append("turn_id < ?")
            params.append(int(before))
        if limit is None:
            rows = self.conn.execute(f"SELECT * FROM raw_turns WHERE {' AND '.join(clauses)} ORDER BY turn_id ASC", params).fetchall()
            return [dict(r) for r in rows]
        rows = self.conn.execute(f"SELECT * FROM raw_turns WHERE {' AND '.join(clauses)} ORDER BY turn_id DESC LIMIT ?", (*params, int(limit))).fetchall()
        return [dict(r) for r in reversed(rows)]

    # ---- Table 2: memory_rules ----

    def next_rule_id(self) -> str:
        if self._rule_seq == 0:
            row = self.conn.execute("SELECT count(*) FROM memory_rules").fetchone()
            self._rule_seq = int(row[0]) if row else 0
        while True:
            self._rule_seq += 1
            cand = f"r_{self._rule_seq:06d}"
            exists = self.conn.execute("SELECT 1 FROM memory_rules WHERE id=?", (cand,)).fetchone()
            if exists is None:
                return cand

    def insert_rule(
        self,
        *,
        rule_id: str | None = None,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        kind: str = "rule",
        memory_type: str = "procedural",
        epistemic_scope: str = "procedural",
        scope_key: str = "global",
        override_key: str = "",
        vfs_path: str | None = None,
        parent_path: str | None = None,
        title: str = "",
        plain: str = "",
        index_summary: str = "",
        trigger_text: str = "",
        confidence: float = 0.85,
        verification_status: str = "verified",
        salience_tag: str = "core_rule",
        always_active: bool = False,
        staleness_status: str = "fresh",
        stale_reason: str = "",
        version: int = 1,
        status: str = "active",
        batch_id: str | None = None,
        snapshot_of: str | None = None,
        source_turn_ids: list[int] | tuple[int, ...] = (),
        derived_from_ids: list[str] | tuple[str, ...] = (),
        source_transcript_ids: list[str] | tuple[str, ...] = (),
        tool_call_ids: list[str] | tuple[str, ...] = (),
        timestamp: float | None = None,
        ingest_time: float | None = None,
        event_time_start: float | None = None,
        root_fact_id: str | None = None,
        supersedes_id: str | None = None,
        valid_from: float | None = None,
        valid_until: float | None = None,
        expires_at: float | None = None,
        occurrence_start: float | None = None,
        occurrence_end: float | None = None,
        is_constraint: bool = False,
        zkeys: list[str] | tuple[str, ...] = (),
        index_search: bool = True,
    ) -> dict[str, Any]:
        rid = rule_id or self.next_rule_id()
        now = float(timestamp if timestamp is not None else (ingest_time if ingest_time is not None else time.time()))
        ev_start = float(event_time_start if event_time_start is not None else now)
        stale_ts = now if staleness_status == "stale" else None
        turns_json = json.dumps([int(t) for t in source_turn_ids], ensure_ascii=False)
        derived_json = json.dumps([str(x) for x in derived_from_ids], ensure_ascii=False)
        tids_json = json.dumps(list(dict.fromkeys(str(x) for x in source_transcript_ids if x)), ensure_ascii=False)
        tc_json = json.dumps(list(dict.fromkeys(str(x) for x in tool_call_ids if x)), ensure_ascii=False)
        update_existing = """
               ON CONFLICT (id) DO UPDATE SET
                   kind=excluded.kind,
                   memory_type=excluded.memory_type,
                   epistemic_scope=excluded.epistemic_scope,
                   scope_key=excluded.scope_key,
                   override_key=excluded.override_key,
                   vfs_path=excluded.vfs_path,
                   parent_path=excluded.parent_path,
                   title=excluded.title,
                   plain=excluded.plain,
                   index_summary=excluded.index_summary,
                   trigger_text=excluded.trigger_text,
                   confidence=excluded.confidence,
                   verification_status=excluded.verification_status,
                   salience_tag=excluded.salience_tag,
                   always_active=excluded.always_active,
                   staleness_status=excluded.staleness_status,
                   stale_reason=excluded.stale_reason,
                   stale_detected_at=excluded.stale_detected_at,
                   version=excluded.version,
                   status=excluded.status,
                   source_turn_ids=excluded.source_turn_ids,
                   derived_from_ids=excluded.derived_from_ids,
                   source_transcript_ids=excluded.source_transcript_ids,
                   tool_call_ids=excluded.tool_call_ids,
                   supersedes_id=excluded.supersedes_id,
                   updated_at=excluded.updated_at
               WHERE memory_rules.user_id=excluded.user_id AND memory_rules.agent_id=excluded.agent_id
                 AND memory_rules.session_id=excluded.session_id""" if rule_id is not None else ""
        write = self.conn.execute(
            f"""INSERT INTO memory_rules(
                   id, user_id, agent_id, session_id, kind, memory_type, epistemic_scope,
                   scope_key, override_key, vfs_path, parent_path, title, plain, index_summary,
                   trigger_text, confidence, verification_status, salience_tag, always_active,
                   staleness_status, stale_reason, stale_detected_at, version, status,
                   batch_id, snapshot_of, source_turn_ids, derived_from_ids, source_transcript_ids,
                   tool_call_ids, event_time_start, ingest_time, mention_time, valid_from, valid_until, expires_at,
                   occurrence_start, occurrence_end, is_constraint, is_stale, root_fact_id, supersedes_id, created_at, updated_at
               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               {update_existing}""",
            (
                rid,
                user_id,
                agent_id,
                session_id,
                kind,
                memory_type,
                epistemic_scope,
                scope_key,
                override_key,
                vfs_path,
                parent_path,
                title,
                plain,
                index_summary,
                trigger_text,
                float(confidence),
                verification_status,
                salience_tag,
                int(bool(always_active)),
                staleness_status,
                stale_reason,
                stale_ts,
                int(version),
                status,
                batch_id,
                snapshot_of,
                turns_json,
                derived_json,
                tids_json,
                tc_json,
                ev_start,
                now,
                now,
                valid_from,
                valid_until,
                expires_at,
                occurrence_start,
                occurrence_end,
                int(bool(is_constraint or always_active or salience_tag == "taboo")),
                int(staleness_status == "stale"),
                root_fact_id or rid,
                supersedes_id,
                now,
                now,
            ),
        )
        if write.rowcount == 0:
            raise ValueError("rule ID belongs to another owner or session")
        if index_search and status != "snapshot" and plain.strip():
            eff_title = "" if (not title or plain.startswith(title)) else title
            full_idx = " ".join(p for p in (eff_title, trigger_text, plain) if p).strip()
            stems = stem_features(full_idx)
            fts_str = f"{full_idx} {' '.join(stems)}" if stems else full_idx
            self.upsert_fts(rid, "rule", user_id, agent_id, tokenize_for_fts(fts_str))
            if self.embedder is not None:
                vec_input = full_idx if is_neural_embedder(self.embedder) else fts_str
                vec = self.embedder.encode([vec_input])[0]
                self.upsert_vector(
                    rid,
                    "rule",
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    scope_key=scope_key,
                    occurrence_start=occurrence_start,
                    vector=vec,
                    model_name=getattr(self.embedder, "model_name", ""),
                )
            self.index_identifiers(rid, full_idx, zkeys=zkeys)
        row = self.conn.execute("SELECT * FROM memory_rules WHERE id=?", (rid,)).fetchone()
        return self._hydrate_rules([row])[0]

    def _hydrate_rules(self, rows) -> list[dict[str, Any]]:
        hydrated = [_hydrate_rule(r) for r in rows]
        if not hydrated:
            return hydrated
        rids = [h["id"] for h in hydrated]
        ph = ",".join("?" for _ in rids)
        try:
            krows = self.conn.execute(
                f"SELECT memory_id, ident, ident_type FROM exact_identifiers WHERE memory_id IN ({ph}) AND ident_type IN ('entity_key','tag_key')",
                rids,
            ).fetchall()
        except Exception:
            krows = []
        by_id = {h["id"]: h for h in hydrated}
        for kr in krows:
            h = by_id.get(str(kr["memory_id"]))
            if h is None:
                continue
            ident = str(kr["ident"])
            if ident not in h["zkeys"]:
                h["zkeys"].append(ident)
            if kr["ident_type"] == "entity_key":
                if ident not in h["entity_z_keys"]:
                    h["entity_z_keys"].append(ident)
            elif kr["ident_type"] == "tag_key":
                if ident not in h["category_z_keys"]:
                    h["category_z_keys"].append(ident)
        return hydrated

    def rules_by_ids(self, rule_ids, *, scope=("default", "default", None)) -> list[dict]:
        ids = list(dict.fromkeys(str(i) for i in rule_ids if i))
        if not ids:
            return []
        where, args = _scope_sql(scope[0], scope[1], scope[2])
        ph = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT * FROM memory_rules WHERE {where} AND status!='snapshot' AND id IN ({ph})",
            (*args, *ids),
        ).fetchall()
        return self._hydrate_rules(rows)

    facts_by_ids = rules_by_ids

    def get_line(self, fact_id: str, *, scope=("default", "default", None), include_deleted: bool = False) -> dict | None:
        if isinstance(fact_id, str) and fact_id.startswith("turn:") and fact_id.split(":", 1)[1].isdigit():
            tid = int(fact_id.split(":", 1)[1])
            rows = self.raw_turns_by_ids([tid], user_id=scope[0], agent_id=scope[1], session_id=scope[2])
            return rows[0] if rows else None
        where, args = _scope_sql(scope[0], scope[1], scope[2])
        del_sql = "" if include_deleted else " AND status!='deleted'"
        row = self.conn.execute(
            f"SELECT * FROM memory_rules WHERE {where} AND id=? AND status!='snapshot'{del_sql}",
            (*args, fact_id),
        ).fetchone()
        return self._hydrate_rules([row])[0] if row is not None else None

    def evidence_fact_states(self, fact_ids, *, scope=("default", "default", None)) -> dict[str, dict]:
        states: dict[str, dict] = {}
        turn_ids: list[int] = []
        rule_ids: list[str] = []
        for fid in fact_ids or ():
            s = str(fid)
            if s.startswith("turn:") and s.split(":", 1)[1].isdigit():
                turn_ids.append(int(s.split(":", 1)[1]))
            else:
                rule_ids.append(s)
        if turn_ids:
            for r in self.raw_turns_by_ids(turn_ids, user_id=scope[0], agent_id=scope[1], session_id=scope[2]):
                states[f"turn:{int(r['turn_id'])}"] = {
                    "id": f"turn:{int(r['turn_id'])}",
                    "status": r.get("status", "active"),
                    "valid_from": r.get("valid_from"),
                    "expires_at": r.get("expires_at"),
                    "is_stale": 0,
                }
        if rule_ids:
            for r in self.rules_by_ids(rule_ids, scope=scope):
                states[r["id"]] = {
                    "id": r["id"],
                    "status": r.get("status", "active"),
                    "valid_from": r.get("valid_from"),
                    "expires_at": r.get("expires_at"),
                    "is_stale": int(bool(r.get("is_stale"))),
                }
        return states

    def has_structured_facts(self, *, user_id="default", agent_id="default") -> bool:
        a_clause, a_args = _agent_sql(agent_id)
        row = self.conn.execute(
            f"SELECT 1 FROM memory_rules WHERE user_id=? AND {a_clause} AND status IN ('active','superseded') LIMIT 1",
            (user_id, *a_args),
        ).fetchone()
        return row is not None

    def snapshot(self, *, scope=("default", "default", None), include_superseded=False, include_cold=True, include_derived=False) -> list[dict]:
        where, args = _scope_sql(scope[0], scope[1], scope[2])
        st_sql = "status IN ('active','superseded')" if include_superseded else "status='active'"
        tier_sql = "" if include_cold else " AND tier!='cold'"
        obs_sql = "" if include_derived else " AND memory_type!='observation'"
        rows = self.conn.execute(
            f"SELECT * FROM memory_rules WHERE {where} AND {st_sql}{tier_sql}{obs_sql} ORDER BY created_at ASC, id ASC",
            args,
        ).fetchall()
        return self._hydrate_rules(rows)

    def list_observations(self, *, user_id="default", agent_id="default", session_id=None, include_stale=False) -> list[dict]:
        where, args = _scope_sql(user_id, agent_id, None)
        stale_sql = "" if include_stale else " AND is_stale=0"
        rows = self.conn.execute(
            f"SELECT * FROM memory_rules WHERE {where} AND status='active' AND memory_type='observation'{stale_sql}",
            args,
        ).fetchall()
        out = []
        for r in self._hydrate_rules(rows):
            if session_id is not None:
                # Enforce strict session provenance: if an observation cites turns or facts, ALL must belong to session_id
                stids = r.get("source_turn_ids") or ()
                dids = r.get("derived_from_ids") or ()
                if stids:
                    vis_t = {int(x["turn_id"]) for x in self.raw_turns_by_ids(stids, user_id=user_id, agent_id=agent_id, session_id=session_id)}
                    if not set(stids) <= vis_t:
                        continue
                if dids:
                    vis_f = {x["id"] for x in self.rules_by_ids(dids, scope=(user_id, agent_id, session_id))}
                    if not set(dids) <= vis_f:
                        continue
                if not stids and not dids and r.get("session_id") not in (session_id, "default"):
                    continue
            r["content"] = r["plain"]
            r["derived_from_fact_ids"] = r["derived_from_ids"]
            out.append(r)
        return out

    def facts_for_turn_ids(
        self,
        turn_ids,
        *,
        user_id="default",
        agent_id="default",
        session_id=None,
        include_superseded=False,
        include_cold=False,
    ) -> dict[int, list[str]]:
        ids = sorted({int(tid) for tid in turn_ids if tid is not None})
        if not ids:
            return {}
        where, args = _scope_sql(user_id, agent_id, session_id, "r.")
        st_sql = "r.status IN ('active','superseded')" if include_superseded else "r.status='active'"
        tier_sql = "" if include_cold else " AND r.tier!='cold'"
        ph = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"""SELECT CAST(je.value AS INTEGER) AS tid, r.id
                FROM memory_rules r, json_each(r.source_turn_ids) je
                WHERE {where} AND {st_sql}{tier_sql} AND CAST(je.value AS INTEGER) IN ({ph})
                ORDER BY r.version DESC, r.ingest_time DESC, r.id""",
            (*args, *ids),
        ).fetchall()
        mapping: dict[int, list[str]] = {}
        for row in rows:
            mapping.setdefault(int(row["tid"]), []).append(str(row["id"]))
        return mapping

    def historical_versions(self, fact_ids, *, scope=("default", "default", None)) -> list[dict]:
        """Return superseded turns or memory_rules revisions linked to ``fact_ids``."""
        out: list[dict] = []
        turn_ids = [int(str(i).split(":", 1)[1]) for i in fact_ids if str(i).startswith("turn:") and str(i).split(":", 1)[1].isdigit()]
        rule_ids = [str(i) for i in fact_ids if i and not str(i).startswith("turn:")]
        where, args = _scope_sql(scope[0], scope[1], scope[2], "r.")
        if turn_ids:
            ph = ",".join("?" for _ in turn_ids)
            rows = self.conn.execute(
                f"SELECT r.* FROM raw_turns r WHERE {where} AND r.superseded_by IN ({ph})",
                (*args, *turn_ids),
            ).fetchall()
            for r in rows:
                out.append({
                    "id": f"turn:{int(r['turn_id'])}",
                    "plain": r["text"],
                    "status": r["status"],
                    "source_turn_ids": [int(r["turn_id"])],
                    "event_time_start": float(r["event_ts"]),
                    "root_fact_id": f"turn:{int(r['turn_id'])}",
                })
        if rule_ids:
            ph = ",".join("?" for _ in rule_ids)
            roots = self.conn.execute(
                f"SELECT DISTINCT COALESCE(r.root_fact_id, r.id) AS rid FROM memory_rules r WHERE {where} AND r.id IN ({ph})",
                (*args, *rule_ids),
            ).fetchall()
            root_ids = [str(x["rid"]) for x in roots if x["rid"]]
            if root_ids:
                rph = ",".join("?" for _ in root_ids)
                rrows = self.conn.execute(
                    f"SELECT r.* FROM memory_rules r WHERE {where} AND r.status IN ('superseded','deleted') AND (r.id IN ({rph}) OR r.root_fact_id IN ({rph})) ORDER BY r.event_time_start ASC, r.version ASC",
                    (*args, *root_ids, *root_ids),
                ).fetchall()
                for r in self._hydrate_rules(rrows):
                    out.append(r)
        return out

    def memory_history(self, key: str, *, scope=("default", "default", None)) -> list[dict]:
        where, args = _scope_sql(scope[0], scope[1], scope[2])
        if isinstance(key, str) and key.startswith("turn:") and key.split(":", 1)[1].isdigit():
            tid = int(key.split(":", 1)[1])
            row = self.conn.execute(f"SELECT * FROM raw_turns WHERE {where} AND turn_id=?", (*args, tid)).fetchone()
            if row is None:
                return []
            if row["slot_key"]:
                rows = self.conn.execute(
                    f"""SELECT * FROM raw_turns
                        WHERE {where} AND scope_key=? AND slot_key=? AND status!='deleted'
                        ORDER BY COALESCE(occurrence_start, event_ts) ASC, turn_id ASC""",
                    (*args, row["scope_key"], row["slot_key"]),
                ).fetchall()
                return [dict(r) for r in rows]
            return [dict(row)]
        # Direct ID / snapshot_of / vfs_path lookup (resolving the full root_fact_id chain!)
        anchor = self.conn.execute(
            f"SELECT id, root_fact_id FROM memory_rules WHERE {where} AND (id=? OR snapshot_of=? OR vfs_path=?) ORDER BY version ASC, created_at ASC LIMIT 1",
            (*args, key, key, key),
        ).fetchone()
        if anchor is not None:
            root_id = str(anchor["root_fact_id"] or anchor["id"])
            rows = self.conn.execute(
                f"""SELECT * FROM memory_rules
                    WHERE {where} AND status!='snapshot' AND (id=? OR root_fact_id=? OR snapshot_of=?)
                    ORDER BY event_time_start ASC, version ASC, created_at ASC, id ASC""",
                (*args, root_id, root_id, root_id),
            ).fetchall()
            return [_hydrate_rule(r) for r in rows]
        # Entity-key lookup (e.g. "事件:设计评审", "人物:老周", or bare entity name)
        needle = key.split(":", 1)[1].strip() if ":" in key else key.strip()
        if not needle:
            return []
        like_pat = f"%{needle}%"
        rows = self.conn.execute(
            f"""SELECT * FROM memory_rules
                WHERE {where} AND status!='snapshot'
                  AND (plain LIKE ? OR title LIKE ? OR override_key LIKE ?)
                ORDER BY event_time_start ASC, version ASC, created_at ASC, id ASC""",
            (*args, like_pat, like_pat, like_pat),
        ).fetchall()
        return [_hydrate_rule(r) for r in rows]

    # ---- Table 3: memory_fts (unified FTS5 for raw_turns + memory_rules) ----

    def upsert_fts(self, doc_id: str, doc_type: str, user_id: str, agent_id: str, fts_tokens: str) -> None:
        self.conn.execute("DELETE FROM memory_fts WHERE doc_id=?", (doc_id,))
        self.conn.execute(
            "INSERT INTO memory_fts(doc_id, doc_type, user_id, agent_id, fts_tokens) VALUES (?,?,?,?,?)",
            (doc_id, doc_type, user_id, agent_id, fts_tokens),
        )

    def delete_fts(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM memory_fts WHERE doc_id=?", (doc_id,))

    def search_raw_turns_fts(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        top_n: int = 40,
    ) -> list[dict]:
        stems = stem_features(query or "")
        ext = f"{query} {' '.join(stems)}" if stems else (query or "")
        terms = list(dict.fromkeys(tokenize_for_fts(ext).split()))
        terms = [t for t in terms if t not in _TURN_FTS_STOP] or terms
        if not terms or top_n <= 0:
            return []
        expression = " OR ".join(f'"{t}"' for t in terms[:128])
        fetch_lim = max(int(top_n) * 3, 96)
        a_clause, a_args = _agent_sql(agent_id)
        fts_rows = self.conn.execute(
            f"""SELECT doc_id, bm25(memory_fts) AS bm25_score
                FROM memory_fts
                WHERE memory_fts MATCH ? AND doc_type='turn' AND user_id=? AND {a_clause}
                ORDER BY bm25_score LIMIT ?""",
            (expression, user_id, *a_args, fetch_lim),
        ).fetchall()
        if not fts_rows:
            return []
        score_by_tid: dict[int, float] = {}
        ordered_tids: list[int] = []
        for fr in fts_rows:
            did = str(fr["doc_id"])
            if did.startswith("turn:") and did.split(":", 1)[1].isdigit():
                tid = int(did.split(":", 1)[1])
                if tid not in score_by_tid:
                    score_by_tid[tid] = float(fr["bm25_score"])
                    ordered_tids.append(tid)
        if not ordered_tids:
            return []
        where, args = _scope_sql(user_id, agent_id, session_id)
        st_sql = "status IN ('active','superseded')" if include_superseded else "status='active'"
        ph = ",".join("?" for _ in ordered_tids)
        rows = self.conn.execute(
            f"SELECT * FROM raw_turns WHERE turn_id IN ({ph}) AND {where} AND {st_sql}",
            (*ordered_tids, *args),
        ).fetchall()
        by_tid = {int(r["turn_id"]): dict(r) for r in rows}
        out: list[dict] = []
        for tid in ordered_tids:
            row = by_tid.get(tid)
            if row is not None:
                row["bm25_score"] = score_by_tid[tid]
                out.append(row)
                if len(out) >= int(top_n):
                    break
        return out

    def search_rules_fts(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        include_cold: bool = False,
        top_n: int = 30,
    ) -> list[dict]:
        stems = stem_features(query or "")
        ext = f"{query} {' '.join(stems)}" if stems else (query or "")
        terms = list(dict.fromkeys(tokenize_for_fts(ext).split()))
        terms = [t for t in terms if t not in _TURN_FTS_STOP] or terms
        if not terms or top_n <= 0:
            return []
        expression = " OR ".join(f'"{t}"' for t in terms[:128])
        fetch_lim = max(int(top_n) * 3, 96)
        a_clause, a_args = _agent_sql(agent_id)
        fts_rows = self.conn.execute(
            f"""SELECT doc_id, bm25(memory_fts) AS bm25_score
                FROM memory_fts
                WHERE memory_fts MATCH ? AND doc_type='rule' AND user_id=? AND {a_clause}
                ORDER BY bm25_score LIMIT ?""",
            (expression, user_id, *a_args, fetch_lim),
        ).fetchall()
        if not fts_rows:
            return []
        score_by_id: dict[str, float] = {}
        ordered_ids: list[str] = []
        for fr in fts_rows:
            rid = str(fr["doc_id"])
            if rid not in score_by_id:
                score_by_id[rid] = float(fr["bm25_score"])
                ordered_ids.append(rid)
        where, args = _scope_sql(user_id, agent_id, session_id)
        st_sql = "status IN ('active','superseded')" if include_superseded else "status='active'"
        tier_sql = "" if include_cold else " AND tier!='cold'"
        ph = ",".join("?" for _ in ordered_ids)
        rows = self.conn.execute(
            f"SELECT * FROM memory_rules WHERE id IN ({ph}) AND {where} AND {st_sql}{tier_sql} AND NOT (memory_type='observation' AND is_stale=1)",
            (*ordered_ids, *args),
        ).fetchall()
        by_id = {r["id"]: r for r in self._hydrate_rules(rows)}
        out: list[dict] = []
        for rid in ordered_ids:
            d = by_id.get(rid)
            if d is not None:
                d["bm25_score"] = score_by_id[rid]
                out.append(d)
                if len(out) >= int(top_n):
                    break
        return out

    # ---- Table 4: memory_vectors (unified vector store for raw_turns + memory_rules) ----

    def _vector_storage_value(self, array):
        return array.tobytes()

    def upsert_vector(
        self,
        doc_id: str,
        doc_type: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        scope_key: str = "global",
        occurrence_start: float | None = None,
        vector=None,
        model_name: str = "",
    ) -> None:
        if vector is None:
            return
        arr = np.asarray(vector, dtype="<f4")
        if arr.ndim != 1 or arr.size == 0:
            return
        self.conn.execute(
            """INSERT INTO memory_vectors(doc_id, doc_type, user_id, agent_id, session_id, scope_key, occurrence_start, dim, vec, model_name)
               VALUES (?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT (doc_id) DO UPDATE SET
                   doc_type=excluded.doc_type,
                   session_id=excluded.session_id,
                   scope_key=excluded.scope_key,
                   occurrence_start=excluded.occurrence_start,
                   dim=excluded.dim,
                   vec=excluded.vec,
                   model_name=excluded.model_name""",
            (doc_id, doc_type, user_id, agent_id, session_id, scope_key, occurrence_start, int(arr.size), self._vector_storage_value(arr), model_name),
        )
        arr_f32 = arr.astype(np.float32, copy=False)
        if self.lance_dir is not None:
            self._lance_upsert(
                doc_id,
                doc_type,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                scope_key=scope_key,
                occurrence_start=occurrence_start,
                vec=arr_f32,
                model_name=model_name,
            )
        else:
            key = (user_id, agent_id, doc_type, model_name)
            self._vec_mem.setdefault(key, {})[doc_id] = (
                session_id,
                scope_key,
                occurrence_start,
                arr_f32,
            )
        self._vec_version += 1

    def delete_vector(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM memory_vectors WHERE doc_id=?", (doc_id,))
        if self.lance_dir is not None:
            self._lance_delete(doc_id)
        self.invalidate_vector_cache()

    def invalidate_vector_cache(self) -> None:
        self._vec_mem.clear()
        self._vec_loaded.clear()
        self._mat_cache.clear()
        self._mat_cache_bytes = 0
        self._vec_version += 1

    def _ensure_vectors_loaded(self, user_id: str, agent_id: str, doc_type: str, model_name: str):
        self._sync_external_changes()
        key = (user_id, agent_id, doc_type, model_name)
        bucket = self._vec_mem.setdefault(key, {})
        if key in self._vec_loaded:
            return bucket
        rows = self.conn.execute(
            """SELECT doc_id, session_id, scope_key, occurrence_start, vec
               FROM memory_vectors
               WHERE user_id=? AND agent_id=? AND doc_type=? AND model_name=?""",
            (user_id, agent_id, doc_type, model_name),
        ).fetchall()
        bucket.clear()
        for r in rows:
            did = str(r["doc_id"])
            blob = bytes(r["vec"]) if isinstance(r["vec"], (bytes, bytearray, memoryview)) else r["vec"]
            vec = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True) if isinstance(blob, bytes) else np.asarray(blob, dtype=np.float32)
            occ = float(r["occurrence_start"]) if r["occurrence_start"] is not None else None
            bucket[did] = (str(r["session_id"]), str(r["scope_key"] or f"user:{user_id}"), occ, vec)
        self._vec_loaded.add(key)
        return bucket

    def search_vectors_by_type(
        self,
        query_vec,
        *,
        doc_type: str,
        user_id: str = "default",
        agent_id: str | tuple[str, ...] | list[str] = "default",
        session_id: str | None = None,
        model_name: str = "",
        top_n: int = 50,
    ) -> list[tuple[str, float, str, float | None]]:
        if query_vec is None or top_n <= 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim != 1 or q.size == 0:
            return []
        self._sync_external_changes()
        aids = _normalize_agent_ids(agent_id)
        if self.lance_dir is not None:
            lance_hits = self._lance_search(
                q,
                doc_type=doc_type,
                user_id=user_id,
                aids=aids,
                session_id=session_id,
                model_name=model_name,
                top_n=top_n,
            )
            if lance_hits is not None:
                return lance_hits
        buckets = [self._ensure_vectors_loaded(user_id, aid, doc_type, model_name) for aid in aids]
        if not any(buckets):
            return []
        cache_key = (user_id, aids, doc_type, session_id, model_name)
        cached = self._mat_cache.get(cache_key)
        if cached is not None and cached[0] == self._vec_version:
            self._mat_cache.move_to_end(cache_key)
            _, dids, scope_by_did, occ_by_did, mat = cached
        else:
            dids = []
            scope_by_did: dict[str, str] = {}
            occ_by_did: dict[str, float | None] = {}
            vecs: list[np.ndarray] = []
            seen_dids: set[str] = set()
            for bucket in buckets:
                for did, (sid, skey, occ, vec) in bucket.items():
                    if did in seen_dids:
                        continue
                    if session_id is not None and sid != session_id:
                        continue
                    if vec.size != q.size:
                        continue
                    seen_dids.add(did)
                    dids.append(did)
                    scope_by_did[did] = skey
                    occ_by_did[did] = occ
                    vecs.append(vec)
            if not vecs:
                return []
            mat = np.vstack(vecs).astype(np.float32, copy=False)
            if cache_key in self._mat_cache:
                self._mat_cache_bytes -= int(self._mat_cache[cache_key][4].nbytes)
                del self._mat_cache[cache_key]
            mat_bytes = int(mat.nbytes)
            while self._mat_cache and (self._mat_cache_bytes + mat_bytes > self._max_mat_cache_bytes):
                _, evicted = self._mat_cache.popitem(last=False)
                self._mat_cache_bytes = max(0, self._mat_cache_bytes - int(evicted[4].nbytes))
            if mat_bytes <= self._max_mat_cache_bytes:
                self._mat_cache[cache_key] = (self._vec_version, dids, scope_by_did, occ_by_did, mat)
                self._mat_cache_bytes += mat_bytes
        if mat.shape[1] != q.size:
            return []
        sims = mat @ q
        k = min(int(top_n) + 12, len(dids))
        if len(dids) > k:
            part = np.argpartition(-sims, k - 1)[:k]
            top_indices = part[np.argsort(-sims[part], kind="stable")]
        else:
            top_indices = np.argsort(-sims, kind="stable")
        return [
            (dids[int(i)], float(sims[int(i)]), scope_by_did[dids[int(i)]], occ_by_did[dids[int(i)]])
            for i in top_indices
            if float(sims[int(i)]) > 0.0
        ]

    def search_rules_hybrid(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        include_cold: bool = False,
        as_of: float | None = None,
        top_n: int = 30,
        rrf_k: int = 60,
    ) -> list[dict]:
        """Hybrid BM25 + dense vector RRF search directly over ``memory_rules``."""
        if not query or not query.strip():
            return []
        stems = stem_features(query)
        q_ext = f"{query} {' '.join(stems)}" if stems else query
        bm25_hits = self.search_lexical(
            q_ext,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_superseded,
            include_cold=include_cold,
            top_n=top_n,
        )
        vec_hits: list[dict] = []
        if self.embedder is not None:
            vec_q = query if is_neural_embedder(self.embedder) else q_ext
            qv = encode_query_vector(self.embedder, vec_q)
            scored = self.search_vectors_by_type(
                qv,
                doc_type="rule",
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                model_name=getattr(self.embedder, "model_name", ""),
                top_n=top_n,
            )
            if scored:
                rule_map = {r["id"]: r for r in self.rules_by_ids([d for d, *_ in scored], scope=(user_id, agent_id, session_id))}
                for did, sim, _, _ in scored:
                    r = rule_map.get(did)
                    if r is None:
                        continue
                    if not include_superseded and r.get("status") != "active":
                        continue
                    if not include_cold and r.get("tier") == "cold":
                        continue
                    if r.get("memory_type") == "observation" and r.get("is_stale"):
                        continue
                    r["vector_score"] = sim
                    vec_hits.append(r)

        scores: dict[str, float] = {}
        by_id: dict[str, dict] = {}
        for rk, r in enumerate(bm25_hits, start=1):
            rid = r["id"]
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rk)
            by_id[rid] = r
        for rk, r in enumerate(vec_hits, start=1):
            rid = r["id"]
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rk)
            if rid not in by_id:
                by_id[rid] = r
            else:
                by_id[rid]["vector_score"] = r.get("vector_score", 0.0)

        out: list[dict] = []
        for rid, sc in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]:
            r = by_id[rid]
            if as_of is not None:
                if r.get("valid_from") is not None and float(r["valid_from"]) > float(as_of):
                    continue
                if r.get("expires_at") is not None and float(r["expires_at"]) <= float(as_of):
                    continue
            r["rule_rrf_score"] = sc
            r["final_score"] = sc
            r.setdefault("ce_score", min(1.0, sc * 25.0))
            out.append(r)
        return out

    # ---- Table 5: exact_identifiers ----

    def index_identifiers(self, memory_id: str, text: str, *, zkeys: list[str] | tuple[str, ...] = ()) -> None:
        from agentmem_core.storage.base import key_type
        from agentmem_core.textutil import normalize_entity
        from agentmem_core.versioning import version_key
        from agentmem_core.versioning import extract_versions

        rows: list[tuple[str, str, str, str]] = []
        for item in extract_identifiers(text or ""):
            rows.append((memory_id, item.ident, item.ident_norm, item.ident_type))
        for ver in extract_versions(text or ""):
            for depth in range(1, ver.precision_depth + 1):
                rows.append((memory_id, ver.literal, version_key(ver.numeric_tuple[:depth]), "version_precision"))
            if ver.qualifier_op != "==":
                rows.append((memory_id, ver.literal, "version-range:" + ver.product_family, "version_precision"))
        for zk in zkeys or ():
            raw_z = str(zk).strip()
            if not raw_z:
                continue
            kt = key_type(raw_z)
            if kt == "noise":
                continue
            norm = normalize_entity(raw_z)
            if norm:
                if kt == "entity":
                    rows.append((memory_id, raw_z, f"ent:{norm}", "entity_key"))
                else:
                    rows.append((memory_id, raw_z, f"tag:{norm}", "tag_key"))
        if rows:
            self.conn.executemany(
                "INSERT OR IGNORE INTO exact_identifiers(memory_id, ident, ident_norm, ident_type) VALUES (?,?,?,?)",
                rows,
            )

    def search_turn_identifiers(
        self,
        ident_norms,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        ident_types=None,
        top_n: int = 32,
    ) -> list[dict]:
        norms = sorted({str(n) for n in ident_norms if n})
        if not norms or top_n <= 0:
            return []
        type_sql = ""
        extra: tuple = ()
        if ident_types:
            tlist = sorted({str(t) for t in ident_types})
            type_sql = f" AND ident_type IN ({','.join('?' for _ in tlist)})"
            extra = tuple(tlist)
        ph = ",".join("?" for _ in norms)
        id_rows = self.conn.execute(
            f"""SELECT memory_id, count(DISTINCT ident_norm) AS hit_cnt
                FROM exact_identifiers
                WHERE ident_norm IN ({ph}){type_sql} AND memory_id LIKE 'turn:%'
                GROUP BY memory_id
                ORDER BY hit_cnt DESC
                LIMIT ?""",
            (*norms, *extra, max(int(top_n) * 4, 128)),
        ).fetchall()
        if not id_rows:
            return []
        hits_by_tid: dict[int, int] = {}
        tids: list[int] = []
        for ir in id_rows:
            mid = str(ir["memory_id"])
            if mid.startswith("turn:") and mid.split(":", 1)[1].isdigit():
                tid = int(mid.split(":", 1)[1])
                hits_by_tid[tid] = int(ir["hit_cnt"])
                tids.append(tid)
        if not tids:
            return []
        where, args = _scope_sql(user_id, agent_id, session_id)
        st_sql = "status IN ('active','superseded')" if include_superseded else "status='active'"
        tph = ",".join("?" for _ in tids)
        rows = self.conn.execute(
            f"SELECT * FROM raw_turns WHERE turn_id IN ({tph}) AND {where} AND {st_sql}",
            (*tids, *args),
        ).fetchall()
        out = [{**dict(r), "exact_ident_hit": hits_by_tid[int(r["turn_id"])]} for r in rows]
        out.sort(key=lambda r: (-int(r["exact_ident_hit"]), -float(r["event_ts"]), -int(r["turn_id"])))
        return out[: int(top_n)]

    def search_rule_identifiers(
        self,
        ident_norms,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        ident_types=None,
        top_n: int = 32,
    ) -> list[dict]:
        norms = sorted({str(n) for n in ident_norms if n})
        if not norms or top_n <= 0:
            return []
        where, args = _scope_sql(user_id, agent_id, session_id, "r.")
        st_sql = "r.status IN ('active','superseded')" if include_superseded else "r.status='active'"
        type_sql = ""
        extra: tuple = ()
        if ident_types:
            tlist = sorted({str(t) for t in ident_types})
            type_sql = f" AND e.ident_type IN ({','.join('?' for _ in tlist)})"
            extra = tuple(tlist)
        ph = ",".join("?" for _ in norms)
        rows = self.conn.execute(
            f"""SELECT r.*, count(DISTINCT e.ident_norm) AS exact_ident_hit
                FROM exact_identifiers e
                JOIN memory_rules r ON e.memory_id = r.id
                WHERE e.ident_norm IN ({ph}){type_sql} AND {where} AND {st_sql}
                GROUP BY r.id
                ORDER BY exact_ident_hit DESC, r.event_time_start DESC, r.id
                LIMIT ?""",
            (*norms, *extra, *args, int(top_n)),
        ).fetchall()
        out = []
        for row in rows:
            d = _hydrate_rule(row)
            d["exact_ident_hit"] = int(row["exact_ident_hit"])
            out.append(d)
        return out

    def identifiers_for(self, memory_ids) -> dict[str, dict[str, str]]:
        ids = list(dict.fromkeys(str(i) for i in (memory_ids or ()) if i))
        if not ids:
            return {}
        ph = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT memory_id, ident_norm, ident_type FROM exact_identifiers WHERE memory_id IN ({ph}) AND ident_type NOT IN ('version_precision','entity_key','tag_key')",
            ids,
        ).fetchall()
        out: dict[str, dict[str, str]] = {i: {} for i in ids}
        for r in rows:
            out.setdefault(str(r["memory_id"]), {})[str(r["ident_norm"])] = str(r["ident_type"])
        return out

    def search_exact_identifiers(
        self,
        identifiers,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        top_n: int = 24,
        **_ignored,
    ) -> list[dict]:
        norms = [getattr(i, "ident_norm", str(i)) for i in (identifiers or ())]
        return self.search_rule_identifiers(
            norms,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_superseded,
            top_n=top_n,
        )


def open_raw_first_store(db_url: str | Path | None = None, *, embedder=None) -> RawFirstStore:
    """Open the consolidated 6+1 table Raw-First store for SQLite, SQLite+LanceDB, or PostgreSQL URLs."""
    raw = str(db_url or ":memory:").strip()
    if raw.startswith(("postgresql://", "postgres://")):
        from agentmem_core.storage.postgres import PostgresStore

        return PostgresStore(raw, embedder=embedder)
    if raw.startswith(("lancedb://", "lance://", "sqlite+lance://")):
        for prefix in ("lancedb:///", "lance:///", "sqlite+lance:///", "lancedb://", "lance://", "sqlite+lance://"):
            if raw.startswith(prefix):
                target = Path(unquote(raw.removeprefix(prefix))).expanduser().resolve()
                if prefix.startswith("sqlite+lance://") and target.suffix in {".db", ".sqlite", ".sqlite3"}:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    return RawFirstStore(target, embedder=embedder, lance_dir=target.parent / f"{target.stem}.lance")
                target.mkdir(parents=True, exist_ok=True)
                return RawFirstStore(target / "memory.db", embedder=embedder, lance_dir=target / "lance_vectors")
    if raw.startswith("sqlite:///"):
        raw = unquote(raw.removeprefix("sqlite:///"))
    elif "://" in raw:
        raise ValueError(f"unsupported database URL scheme: {raw!r}")
    return RawFirstStore(raw, embedder=embedder)
