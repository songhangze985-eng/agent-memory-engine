"""L0 Episode Log: cold JSONL.gz archive + first-class raw_turns FTS5 & dense vector RRF."""
from __future__ import annotations

import hashlib
import re
import tempfile
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from agentmem_core.chrono import occurrence, resolve_temporal_spans
from agentmem_core.linguistics import index_text, stem_features
from agentmem_core.textutil import strip_step_tags
from agentmem_core.vfs.models import TranscriptRecord
from agentmem_core.vfs.transcripts import LocalChunkTranscriptStore, TranscriptStore

_GENERIC_SPEAKERS = frozenset({"user", "assistant", "system", "agent", "tool", ""})


def build_turn_index_text(
    text: str,
    *,
    speaker: str | None = None,
    mention_time: float | None = None,
) -> tuple[str, float | None]:
    """Build deterministic Raw-First index text (stems + speaker attribution + resolved dates).

    Never mutates the stored verbatim ``raw_turns.text``.
    """
    clean = strip_step_tags(text or "").strip()
    if not clean:
        return "", None
    sp = speaker.strip() if (speaker and speaker.strip().casefold() not in _GENERIC_SPEAKERS) else None
    spans = resolve_temporal_spans(clean, mention_time) if mention_time is not None else ()
    primary = occurrence(clean, spans) if spans else None
    occ_ts = float(primary.start) if (primary and primary.start is not None) else None
    return index_text(clean, sp, spans), occ_ts


def default_episode_dir(db_url: str | Path | None) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    raw = str(db_url or "")
    if raw and not raw.startswith(("postgresql://", "postgres://", ":memory:")):
        cleaned = raw
        for prefix in (
            "lancedb:///",
            "lance:///",
            "sqlite+lance:///",
            "lancedb://",
            "lance://",
            "sqlite+lance://",
            "sqlite:///",
        ):
            if cleaned.startswith(prefix):
                from urllib.parse import unquote

                cleaned = unquote(cleaned.removeprefix(prefix))
                break
        base = Path(cleaned).expanduser().resolve()
        target = (base / "l0_episodes") if base.suffix not in {".db", ".sqlite", ".sqlite3"} else (base.parent / f"{base.stem}_l0_episodes")
        return target, None
    tmp = tempfile.TemporaryDirectory(prefix="memengine_l0_ep_")
    return Path(tmp.name), tmp


class EpisodeLog:
    """Source-of-truth L0 episode log (never vectorized) with FTS5 lexical turn fallback."""

    def __init__(
        self,
        store,
        *,
        db_url: str | Path | None = None,
        transcript_dir: str | Path | None = None,
        transcript_store: TranscriptStore | None = None,
    ):
        self.store = store
        self._temp_dir: tempfile.TemporaryDirectory | None = None
        if transcript_store is not None:
            self.cold_store = transcript_store
        else:
            if transcript_dir is None:
                target, self._temp_dir = default_episode_dir(db_url)
            else:
                target = Path(transcript_dir)
            self.cold_store = LocalChunkTranscriptStore(target)
        self._is_pg = type(store).__name__.startswith("Postgres")
        self._vec_version = 0
        self._turn_vec_mem: dict[tuple[str, str, str], dict[int, tuple[str, str, float | None, np.ndarray]]] = {}
        self._turn_vec_loaded: set[tuple[str, str, str]] = set()
        self._turn_mat_cache: dict[
            tuple[str, str, str | None, str],
            tuple[int, list[int], dict[int, str], dict[int, float | None], np.ndarray],
        ] = {}
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.store.conn.execute(
            """CREATE TABLE IF NOT EXISTS ingest_idempotency (
                user_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                turn_id BIGINT NOT NULL,
                transcript_id TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                created_at DOUBLE PRECISION NOT NULL,
                PRIMARY KEY (user_id, agent_id, idempotency_key)
            )"""
        )
        self.store.conn.execute(
            """CREATE TABLE IF NOT EXISTS episode_turn_map (
                turn_id BIGINT PRIMARY KEY,
                transcript_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                session_id TEXT NOT NULL
            )"""
        )
        blob_type = "BYTEA" if self._is_pg else "BLOB"
        int_pk = "BIGINT PRIMARY KEY" if self._is_pg else "INTEGER PRIMARY KEY"
        self.store.conn.execute(
            f"""CREATE TABLE IF NOT EXISTS turn_vectors (
                turn_id {int_pk},
                user_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                scope_key TEXT NOT NULL DEFAULT 'global',
                occurrence_start DOUBLE PRECISION,
                dim INTEGER NOT NULL,
                vec {blob_type} NOT NULL,
                model_name TEXT NOT NULL DEFAULT ''
            )"""
        )
        try:
            self.store.conn.execute("ALTER TABLE turn_vectors ADD COLUMN occurrence_start DOUBLE PRECISION")
        except Exception:
            try:
                self.store.conn.rollback()
            except Exception:
                pass
        self.store.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_turn_vectors_scope ON turn_vectors(user_id, agent_id, session_id)"
        )
        self.store.conn.commit()

    def close(self) -> None:
        try:
            self.cold_store.flush()
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None

    def lookup_idempotency(self, *, user_id: str, agent_id: str, idempotency_key: str) -> dict | None:
        row = self.store.conn.execute(
            """SELECT turn_id, transcript_id, payload_hash, created_at
               FROM ingest_idempotency
               WHERE user_id=? AND agent_id=? AND idempotency_key=?""",
            (user_id, agent_id, idempotency_key),
        ).fetchone()
        return dict(row) if row is not None else None

    def record_idempotency(
        self,
        *,
        user_id: str,
        agent_id: str,
        idempotency_key: str,
        turn_id: int,
        transcript_id: str,
        text: str,
        timestamp: float,
    ) -> None:
        digest = hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:32]
        self.store.conn.execute(
            """INSERT INTO ingest_idempotency(user_id, agent_id, idempotency_key, turn_id, transcript_id, payload_hash, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (user_id, agent_id, idempotency_key) DO NOTHING""",
            (user_id, agent_id, idempotency_key, int(turn_id), transcript_id, digest, float(timestamp)),
        )

    def append_cold(
        self,
        *,
        turn_id: int,
        user_id: str,
        agent_id: str,
        session_id: str,
        role: str,
        text: str,
        timestamp: float | None = None,
        speaker: str | None = None,
        metadata: dict | None = None,
    ) -> TranscriptRecord:
        stamp = time.time() if timestamp is None else float(timestamp)
        meta = dict(metadata or {})
        meta["turn_id"] = int(turn_id)
        rec = self.cold_store.append(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            role=role,
            text=text,
            timestamp=stamp,
            speaker=speaker,
            metadata=meta,
        )
        self.store.conn.execute(
            """INSERT INTO episode_turn_map(turn_id, transcript_id, user_id, agent_id, session_id)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT (turn_id) DO UPDATE SET transcript_id=excluded.transcript_id""",
            (int(turn_id), rec.transcript_id, user_id, agent_id, session_id),
        )
        return rec

    def index_turn_vector(
        self,
        turn_id: int,
        text: str,
        *,
        embedder=None,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        scope_key: str | None = None,
        speaker: str | None = None,
        mention_time: float | None = None,
        indexed_text: str | None = None,
        occurrence_start: float | None = None,
        vector=None,
    ) -> None:
        """Index turn text (with deterministic stems/speaker/dates) into ``turn_vectors``."""
        if indexed_text is not None:
            idx_str = indexed_text.strip()
            occ_ts = occurrence_start
        else:
            idx_str, occ_ts = build_turn_index_text(text, speaker=speaker, mention_time=mention_time)
            if occurrence_start is not None:
                occ_ts = occurrence_start
        if not idx_str or (embedder is None and vector is None):
            return
        raw_vec = vector if vector is not None else embedder.encode([idx_str])[0]
        arr = np.asarray(raw_vec, dtype="<f4")
        if arr.ndim != 1 or arr.size == 0:
            return
        model_name = getattr(embedder, "model_name", "") if embedder is not None else ""
        eff_scope = scope_key or (f"user:{user_id}" if user_id else "global")
        self.store.conn.execute(
            """INSERT INTO turn_vectors(turn_id, user_id, agent_id, session_id, scope_key, occurrence_start, dim, vec, model_name)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (turn_id) DO UPDATE SET
                 session_id=excluded.session_id,
                 scope_key=excluded.scope_key,
                 occurrence_start=excluded.occurrence_start,
                 dim=excluded.dim,
                 vec=excluded.vec,
                 model_name=excluded.model_name""",
            (int(turn_id), user_id, agent_id, session_id, eff_scope, occ_ts, int(arr.size), arr.tobytes(), model_name),
        )
        key = (user_id, agent_id, model_name)
        self._turn_vec_mem.setdefault(key, {})[int(turn_id)] = (
            session_id,
            eff_scope,
            occ_ts,
            arr.astype(np.float32, copy=False),
        )
        self._vec_version += 1

    def invalidate_vector_cache(self) -> None:
        self._turn_vec_mem.clear()
        self._turn_vec_loaded.clear()
        self._turn_mat_cache.clear()
        self._vec_version += 1

    def _ensure_vectors_loaded(self, user_id: str, agent_id: str, model_name: str) -> dict[int, tuple[str, str, float | None, np.ndarray]]:
        key = (user_id, agent_id, model_name)
        bucket = self._turn_vec_mem.setdefault(key, {})
        if key in self._turn_vec_loaded:
            return bucket
        cnt_row = self.store.conn.execute(
            "SELECT count(*) AS cnt FROM turn_vectors WHERE user_id=? AND agent_id=? AND model_name=?",
            (user_id, agent_id, model_name),
        ).fetchone()
        db_cnt = int(cnt_row["cnt"]) if cnt_row else 0
        if db_cnt > len(bucket):
            rows = self.store.conn.execute(
                """SELECT turn_id, session_id, scope_key, occurrence_start, vec
                   FROM turn_vectors
                   WHERE user_id=? AND agent_id=? AND model_name=?""",
                (user_id, agent_id, model_name),
            ).fetchall()
            for r in rows:
                tid = int(r["turn_id"])
                if tid in bucket:
                    continue
                blob = bytes(r["vec"]) if isinstance(r["vec"], (bytes, bytearray, memoryview)) else r["vec"]
                vec = np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True) if isinstance(blob, bytes) else np.asarray(blob, dtype=np.float32)
                occ = float(r["occurrence_start"]) if r["occurrence_start"] is not None else None
                bucket[tid] = (str(r["session_id"]), str(r["scope_key"] or f"user:{user_id}"), occ, vec)
        self._turn_vec_loaded.add(key)
        return bucket

    def search_vectors(
        self,
        query_vec,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        model_name: str = "",
        top_n: int = 50,
    ) -> list[dict]:
        """Fast dense cosine search over indexed raw turns."""
        if query_vec is None or top_n <= 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim != 1 or q.size == 0:
            return []
        bucket = self._ensure_vectors_loaded(user_id, agent_id, model_name)
        if not bucket:
            return []

        cache_key = (user_id, agent_id, session_id, model_name)
        cached = self._turn_mat_cache.get(cache_key)
        if cached is not None and cached[0] == self._vec_version:
            _, tids, scope_by_tid, occ_by_tid, mat = cached
        else:
            tids = []
            scope_by_tid: dict[int, str] = {}
            occ_by_tid: dict[int, float | None] = {}
            vecs: list[np.ndarray] = []
            for tid, (sid, skey, occ, vec) in bucket.items():
                if session_id is not None and sid != session_id:
                    continue
                if vec.size != q.size:
                    continue
                tids.append(tid)
                scope_by_tid[tid] = skey
                occ_by_tid[tid] = occ
                vecs.append(vec)
            if not vecs:
                return []
            mat = np.vstack(vecs).astype(np.float32, copy=False)
            self._turn_mat_cache[cache_key] = (self._vec_version, tids, scope_by_tid, occ_by_tid, mat)

        if mat.shape[1] != q.size:
            return []
        sims = mat @ q
        k = min(int(top_n), len(tids))
        if len(tids) > k:
            part = np.argpartition(-sims, k - 1)[:k]
            top_indices = part[np.argsort(-sims[part], kind="stable")]
        else:
            top_indices = np.argsort(-sims, kind="stable")

        scored: list[tuple[int, float]] = [
            (tids[int(i)], float(sims[int(i)]))
            for i in top_indices
            if float(sims[int(i)]) > 0.0
        ]
        if not scored:
            return []

        chosen_tids = [tid for tid, _ in scored]
        placeholders = ",".join("?" for _ in chosen_tids)
        rows = self.store.conn.execute(
            f"""SELECT turn_id, session_id, role, text, event_ts, ingest_ts, speaker, mention_time
                FROM raw_turns
                WHERE user_id=? AND agent_id=? AND turn_id IN ({placeholders})""",
            (user_id, agent_id, *chosen_tids),
        ).fetchall()
        row_by_tid = {int(r["turn_id"]): dict(r) for r in rows}
        out: list[dict] = []
        for tid, sim in scored:
            row = row_by_tid.get(tid)
            if row is None:
                continue
            row["vec_score"] = sim
            row["scope_key"] = scope_by_tid.get(tid, f"user:{user_id}" if user_id else "global")
            row["occurrence_start"] = occ_by_tid.get(tid)
            out.append(row)
        return out

    def search_fts(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        top_n: int = 30,
    ) -> list[dict]:
        """Turn-level BM25 search directly over ``raw_turns_fts``."""
        return self.store.search_raw_turns_fts(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            top_n=top_n,
        )

    def search_hybrid_rrf(
        self,
        query: str,
        *,
        embedder=None,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        reference_time: float | None = None,
        top_n: int = 50,
        rrf_k: int = 60,
    ) -> list[dict]:
        """First-class turn-level hybrid RRF (BM25 + dense cosine + speaker/calendar signals)."""
        q_stems = stem_features(query or "")
        q_ext = (f"{query} {' '.join(q_stems)}").strip() if q_stems else (query or "")

        bm25_hits = self.search_fts(
            q_ext,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            top_n=top_n,
        )
        vec_hits: list[dict] = []
        model_name = getattr(embedder, "model_name", "") if embedder is not None else ""
        if embedder is not None and q_ext:
            q_vec = np.asarray(embedder.encode([q_ext])[0], dtype=np.float32)
            vec_hits = self.search_vectors(
                q_vec,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                model_name=model_name,
                top_n=top_n,
            )
        if not bm25_hits and not vec_hits:
            return []

        bucket = self._turn_vec_mem.get((user_id, agent_id, model_name), {})
        default_scope = f"user:{user_id}" if user_id else "global"
        scores: dict[int, float] = {}
        by_tid: dict[int, dict] = {}
        bm25_ranks: dict[int, int] = {}
        vec_ranks: dict[int, int] = {}

        for rank, h in enumerate(bm25_hits, start=1):
            tid = int(h["turn_id"])
            scores[tid] = scores.get(tid, 0.0) + 1.0 / (rrf_k + rank)
            bm25_ranks[tid] = rank
            entry = dict(h)
            if tid in bucket:
                entry["scope_key"] = bucket[tid][1]
                entry["occurrence_start"] = bucket[tid][2]
            else:
                entry.setdefault("scope_key", default_scope)
            by_tid[tid] = entry

        for rank, h in enumerate(vec_hits, start=1):
            tid = int(h["turn_id"])
            scores[tid] = scores.get(tid, 0.0) + 1.0 / (rrf_k + rank)
            vec_ranks[tid] = rank
            if tid not in by_tid:
                by_tid[tid] = dict(h)
            else:
                by_tid[tid]["vec_score"] = h.get("vec_score", 0.0)
                if "scope_key" in h:
                    by_tid[tid]["scope_key"] = h["scope_key"]
                if h.get("occurrence_start") is not None:
                    by_tid[tid]["occurrence_start"] = h["occurrence_start"]

        # Deterministic speaker-attribution & temporal-window corroboration boosts
        q_low = (query or "").casefold()
        q_wins = (
            [s for s in resolve_temporal_spans(query or "", reference_time) if s.start is not None or s.end is not None]
            if reference_time is not None
            else []
        )
        for tid, row in by_tid.items():
            sp = str(row.get("speaker") or "").strip()
            if sp and sp.casefold() not in _GENERIC_SPEAKERS:
                if re.search(r"(?<!\w)" + re.escape(sp.casefold()) + r"(?!\w)", q_low):
                    scores[tid] += 0.006
            if q_wins:
                hit_t = row.get("occurrence_start")
                if hit_t is None:
                    hit_t = row.get("mention_time") if row.get("mention_time") is not None else row.get("event_ts")
                if hit_t is not None:
                    ft = float(hit_t)
                    for w in q_wins:
                        ws = w.start if w.start is not None else -1e18
                        we = w.end if w.end is not None else 1e18
                        if ws - 86400.0 <= ft <= we + 86400.0:
                            scores[tid] += 0.010
                            break

        ordered_tids = [tid for tid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]
        out: list[dict] = []
        for tid in ordered_tids:
            row = by_tid[tid]
            row["turn_rrf_score"] = scores[tid]
            row["bm25_rank"] = bm25_ranks.get(tid)
            row["vec_rank"] = vec_ranks.get(tid)
            out.append(row)
        return out

    def indexed_turn_ids(self, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> list[int]:
        if session_id is not None:
            rows = self.store.conn.execute(
                "SELECT turn_id FROM raw_turns WHERE user_id=? AND agent_id=? AND session_id=?",
                (user_id, agent_id, session_id),
            ).fetchall()
        else:
            rows = self.store.conn.execute(
                "SELECT turn_id FROM raw_turns WHERE user_id=? AND agent_id=?",
                (user_id, agent_id),
            ).fetchall()
        return [int(r["turn_id"]) for r in rows]

    def iter_episodes(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
    ) -> Iterator[TranscriptRecord]:
        return self.cold_store.iter_session(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            since_ts=since_ts,
            until_ts=until_ts,
        )

    def stats(self, *, user_id: str = "default", agent_id: str = "default") -> dict:
        cold = self.cold_store.stats(user_id=user_id, agent_id=agent_id) if hasattr(self.cold_store, "stats") else {}
        row = self.store.conn.execute(
            "SELECT count(*) AS cnt FROM raw_turns WHERE user_id=? AND agent_id=?",
            (user_id, agent_id),
        ).fetchone()
        tv_row = self.store.conn.execute(
            "SELECT count(*) AS cnt FROM turn_vectors WHERE user_id=? AND agent_id=?",
            (user_id, agent_id),
        ).fetchone()
        return {
            **cold,
            "fts_indexed_turns": int(row["cnt"]) if row else 0,
            "turn_vectors": int(tv_row["cnt"]) if tv_row else 0,
            "l0_vectors": 0,  # Hard invariant: L0 cold .jsonl.gz archives are NEVER vectorized.
        }
