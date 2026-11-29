"""Virtual Filesystem (VFS) models, L0 cold transcript store, and unified-backed compatibility shim.

Legacy independent v2 VFS storage (``vfs/store.py``, ``vfs/engine.py``, ``vfs/index.py``) has been
retired in favor of the single consolidated 6-table ``UnifiedMemoryEngine`` + ``VFSView``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from agentmem_core.storage.raw_first import open_raw_first_store as open_vfs_store
from agentmem_core.vfs.models import (
    LAYERS,
    MAX_INDEX_SUMMARY_CHARS,
    SALIENCE_TAGS,
    SALIENCE_WRITE_GUIDE,
    VERIFICATION_STATUSES,
    MemoryNode,
    OptimisticLockError,
    TranscriptRecord,
    enforce_rule_state_machine,
    evaluate_salience_gate,
    format_structured_rule,
    make_index_summary,
    parse_structured_rule,
)
from agentmem_core.vfs.tools import VFSTools
from agentmem_core.vfs.transcripts import LocalChunkTranscriptStore, S3TranscriptStore, TranscriptStore

W_VERIFIED = 1.0
W_UNVERIFIED = 0.7


class VFSMemoryEngine:
    """Thin backward-compatibility wrapper routing VFS operations onto the 6-table ``UnifiedMemoryEngine``."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        db_url: str | None = None,
        transcript_dir: str | Path | None = None,
        transcript_store=None,
        embedder=None,
        max_notes_per_dir: int = 10,
        max_dir_tokens: int = 3000,
        **_ignored,
    ):
        from agentmem_core.compat.v1_shim import UnifiedVFSShim
        from agentmem_core.core.engine import UnifiedMemoryEngine

        self.unified = UnifiedMemoryEngine(
            db_path=db_path,
            db_url=db_url,
            transcript_dir=transcript_dir,
            transcript_store=transcript_store,
            vector=embedder,
            profile="coding",
        )
        self.unified.vfs.max_notes_per_dir = max(2, int(max_notes_per_dir))
        self.unified.vfs.max_dir_tokens = max(256, int(max_dir_tokens))
        self._shim = UnifiedVFSShim(self.unified)
        self.store = self.unified.store

    def close(self) -> None:
        self.unified.close()

    def health_check(self) -> dict[str, Any]:
        return self._shim.health_check()

    def append_transcript(self, text: str, **kwargs: Any) -> dict[str, Any]:
        return self._shim.append_transcript(text, **kwargs)

    def write(self, path: str, **kwargs: Any) -> dict[str, Any]:
        return self._shim.write(path=path, **kwargs)

    def write_rule(self, path: str, **kwargs: Any) -> dict[str, Any]:
        return self._shim.write_rule(path=path, **kwargs)

    def read_note(self, path: str, **kwargs: Any) -> dict[str, Any] | None:
        return self._shim.read_note(path, **kwargs)

    def tree_outline(self, path: str = "/", *, layer: str = "L2", **kwargs: Any) -> str:
        _ = layer
        return self._shim.tree_outline(path, **kwargs)

    def search(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return self._shim.search(query, **kwargs)

    def build_context(self, query: str, **kwargs: Any) -> dict[str, Any]:
        return self._shim.build_context(query, **kwargs)

    def compact_directory(self, dir_path: str, **kwargs: Any) -> dict[str, Any]:
        return self._shim.compact_directory(dir_path, **kwargs)

    def rollback(self, path: str | None = None, *, snapshot_id: str | None = None, dream_batch_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
        return self._shim.rollback(path=path, snapshot_id=snapshot_id, dream_batch_id=dream_batch_id, **kwargs)

    def rollback_batch(self, dream_batch_id: str, **kwargs: Any) -> int:
        res = self._shim.rollback(dream_batch_id=dream_batch_id, **kwargs)
        return int(res.get("count", 0))

    def as_tools(self, *, user_id: str = "default", agent_id: str = "default"):
        return self.unified.as_tools(user_id=user_id, agent_id=agent_id)


__all__ = [
    "LAYERS",
    "MAX_INDEX_SUMMARY_CHARS",
    "SALIENCE_TAGS",
    "SALIENCE_WRITE_GUIDE",
    "VERIFICATION_STATUSES",
    "W_VERIFIED",
    "W_UNVERIFIED",
    "MemoryNode",
    "OptimisticLockError",
    "TranscriptRecord",
    "evaluate_salience_gate",
    "format_structured_rule",
    "parse_structured_rule",
    "enforce_rule_state_machine",
    "make_index_summary",
    "TranscriptStore",
    "LocalChunkTranscriptStore",
    "S3TranscriptStore",
    "open_vfs_store",
    "VFSMemoryEngine",
    "VFSTools",
]
