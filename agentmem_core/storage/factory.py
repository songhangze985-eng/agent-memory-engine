"""Resolve a local SQLite path, SQLite+LanceDB hybrid URI, or PostgreSQL DSN onto the unified 6+1 store."""
from __future__ import annotations

from agentmem_core.env import getenv_compat
from agentmem_core.storage.raw_first import RawFirstStore, open_raw_first_store


def open_store(db_url=None, *, path=":memory:", embedder=None) -> RawFirstStore:
    target = str(db_url or (getenv_compat("DB_URL") if str(path) == ":memory:" else None) or path)
    return open_raw_first_store(target or ":memory:", embedder=embedder)
