"""Compatibility imports aliasing the original Store / SQLiteStore names onto RawFirstStore."""
from agentmem_core.storage.base import DEFAULT_SCOPE, RecallFilter, key_type
from agentmem_core.storage.raw_first import RawFirstStore

SQLiteStore = RawFirstStore
Store = RawFirstStore

__all__ = ["Store", "SQLiteStore", "RawFirstStore", "DEFAULT_SCOPE", "RecallFilter", "key_type"]
