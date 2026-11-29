"""Unified Rule/Belief Ledger over the single ``memory_rules`` core table (with inline rollback snapshots)."""
from __future__ import annotations

import json
import time
import uuid

from agentmem_core.core.scopes import ScopeChain, normalize_override_key, normalize_scope_key
from agentmem_core.storage.raw_first import _agent_sql
from agentmem_core.vfs.models import (
    OptimisticLockError,
    make_index_summary,
    normalize_dir_path,
    normalize_node_path,
)

FACT_KINDS = ("world", "experience", "preference", "belief", "rule", "observation")
SALIENCE_TAGS = ("normal", "preference", "taboo", "core_rule", "warning")
VERIFICATION_STATES = ("unverified", "verified")
STALENESS_STATES = ("fresh", "stale", "unverified")


class UnifiedFactLedger:
    """Single-source-of-truth ledger over ``memory_rules``.

    Stores high-signal procedural rules, distilled beliefs/observations, and inline
    pre-mutation rollback snapshots (``status='snapshot'``) in ONE table with zero side tables.
    """

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _decode_row(row) -> dict:
        data = dict(row)
        data["fact_id"] = data.get("id") or data.get("fact_id")
        data["id"] = data["fact_id"]
        data["always_active"] = bool(data.get("always_active"))
        data["version"] = int(data.get("version") or 1)
        data.setdefault("scope_key", "global")
        data.setdefault("override_key", "")
        data.setdefault("staleness_status", "fresh")
        data.setdefault("stale_reason", "")
        for field in ("source_transcript_ids", "source_turn_ids", "derived_from_ids"):
            raw = data.get(field)
            if isinstance(raw, str):
                try:
                    data[field] = json.loads(raw)
                except Exception:
                    data[field] = []
            elif raw is None:
                data[field] = []
        return data

    def attach(
        self,
        *,
        fact_id: str,
        user_id: str = "default",
        agent_id: str = "default",
        kind: str = "rule",
        scope_key: str | None = None,
        override_key: str = "",
        vfs_path: str | None = None,
        title: str = "",
        content: str = "",
        index_summary: str = "",
        verification_status: str = "verified",
        salience_tag: str = "normal",
        always_active: bool = False,
        staleness_status: str = "fresh",
        stale_reason: str = "",
        source_transcript_ids: list[str] | tuple[str, ...] = (),
        source_turn_ids: list[int] | tuple[int, ...] = (),
        derived_from_ids: list[str] | tuple[str, ...] = (),
        expected_version: int | None = None,
        batch_id: str | None = None,
        timestamp: float | None = None,
    ) -> dict:
        if kind not in FACT_KINDS:
            raise ValueError(f"kind must be one of {FACT_KINDS}, got {kind!r}")
        if verification_status not in VERIFICATION_STATES:
            raise ValueError(f"verification_status must be one of {VERIFICATION_STATES}")
        if staleness_status not in STALENESS_STATES:
            raise ValueError(f"staleness_status must be one of {STALENESS_STATES}")
        now = time.time() if timestamp is None else float(timestamp)
        norm_scope = normalize_scope_key(scope_key or (f"user:{user_id}" if user_id else "global"))
        norm_override = normalize_override_key(override_key)
        norm_path: str | None = None
        parent_path: str | None = None
        if vfs_path:
            parent_path, norm_path = normalize_node_path(vfs_path)

        existing = (
            self.get_active_by_path(norm_path, user_id=user_id, agent_id=agent_id, scope_key=norm_scope)
            if norm_path
            else None
        )
        if expected_version is not None:
            actual_version = existing["version"] if existing else 0
            if actual_version != expected_version:
                raise OptimisticLockError(norm_path or fact_id, expected_version, actual_version)

        next_version = 1
        if existing is not None:
            self._save_snapshot(existing, batch_id=batch_id, timestamp=now)
            next_version = int(existing["version"]) + 1
            if existing["fact_id"] != fact_id:
                self.store.conn.execute(
                    "UPDATE memory_rules SET status='superseded', valid_until=?, vfs_path=NULL, parent_path=NULL, updated_at=? WHERE id=?",
                    (now, now, existing["fact_id"]),
                )

        summary = make_index_summary(title or norm_path or fact_id, content, index_summary)
        tids = list(dict.fromkeys(str(t) for t in source_transcript_ids if t))
        stale_ts = now if staleness_status == "stale" else None

        exists_row = self.store.conn.execute("SELECT id FROM memory_rules WHERE id=?", (fact_id,)).fetchone()
        if exists_row is not None:
            self.store.conn.execute(
                """UPDATE memory_rules SET
                       kind=?, scope_key=?, override_key=?, vfs_path=?, parent_path=?,
                       title=?, index_summary=?, verification_status=?, salience_tag=?,
                       always_active=?, staleness_status=?, stale_reason=?, stale_detected_at=?,
                       is_stale=?, version=?, source_transcript_ids=?, updated_at=?
                   WHERE id=?""",
                (
                    kind,
                    norm_scope,
                    norm_override,
                    norm_path,
                    parent_path,
                    title,
                    summary,
                    verification_status,
                    salience_tag,
                    int(bool(always_active)),
                    staleness_status,
                    stale_reason,
                    stale_ts,
                    int(staleness_status == "stale"),
                    next_version,
                    json.dumps(tids, ensure_ascii=False),
                    now,
                    fact_id,
                ),
            )
        else:
            self.store.insert_rule(
                rule_id=fact_id,
                user_id=user_id,
                agent_id=agent_id,
                kind=kind,
                memory_type="procedural" if kind == "rule" else ("observation" if kind == "observation" else "fact"),
                epistemic_scope="procedural" if kind == "rule" else ("opinion" if kind == "belief" else "world"),
                scope_key=norm_scope,
                override_key=norm_override,
                vfs_path=norm_path,
                parent_path=parent_path,
                title=title,
                plain=content,
                index_summary=summary,
                verification_status=verification_status,
                salience_tag=salience_tag,
                always_active=always_active,
                staleness_status=staleness_status,
                stale_reason=stale_reason,
                version=next_version,
                source_turn_ids=source_turn_ids,
                derived_from_ids=derived_from_ids,
                source_transcript_ids=tids,
                timestamp=now,
            )
        return self.get_meta(fact_id)

    def set_staleness(
        self,
        fact_id: str,
        *,
        staleness_status: str,
        stale_reason: str = "",
        timestamp: float | None = None,
    ) -> dict | None:
        if staleness_status not in STALENESS_STATES:
            raise ValueError(f"staleness_status must be one of {STALENESS_STATES}")
        now = time.time() if timestamp is None else float(timestamp)
        detected = now if staleness_status == "stale" else None
        self.store.conn.execute(
            """UPDATE memory_rules
               SET staleness_status=?, stale_reason=?, stale_detected_at=?, is_stale=?, updated_at=?
               WHERE id=?""",
            (staleness_status, stale_reason, detected, int(staleness_status == "stale"), now, fact_id),
        )
        self.store.conn.commit()
        return self.get_meta(fact_id)

    def _save_snapshot(self, row: dict, *, batch_id: str | None = None, timestamp: float | None = None) -> str:
        """Save an inline rollback snapshot row inside ``memory_rules`` (status='snapshot')."""
        snap_id = f"snap_{uuid.uuid4().hex[:14]}"
        now = time.time() if timestamp is None else float(timestamp)
        tids = row.get("source_transcript_ids") or []
        turns = row.get("source_turn_ids") or []
        derived = row.get("derived_from_ids") or []
        self.store.insert_rule(
            rule_id=snap_id,
            user_id=row["user_id"],
            agent_id=row["agent_id"],
            session_id=row.get("session_id", "default"),
            kind=row.get("kind", "rule"),
            memory_type=row.get("memory_type", "procedural"),
            epistemic_scope=row.get("epistemic_scope", "procedural"),
            scope_key=row.get("scope_key", "global"),
            override_key=row.get("override_key", ""),
            vfs_path=row.get("vfs_path"),
            parent_path=row.get("parent_path"),
            title=row.get("title", ""),
            plain=row.get("plain", "") or row.get("content", ""),
            index_summary=row.get("index_summary", ""),
            trigger_text=row.get("trigger_text", ""),
            confidence=float(row.get("confidence", 0.85)),
            verification_status=row.get("verification_status", "verified"),
            salience_tag=row.get("salience_tag", "normal"),
            always_active=bool(row.get("always_active")),
            staleness_status=row.get("staleness_status", "fresh"),
            stale_reason=row.get("stale_reason", ""),
            version=int(row.get("version", 1)),
            status="snapshot",
            batch_id=batch_id,
            snapshot_of=row["fact_id"],
            source_turn_ids=turns,
            derived_from_ids=derived,
            source_transcript_ids=tids,
            timestamp=now,
            index_search=False,
        )
        return snap_id

    def get_meta(self, fact_id: str) -> dict | None:
        row = self.store.conn.execute(
            "SELECT * FROM memory_rules WHERE id=? AND status != 'snapshot'",
            (fact_id,),
        ).fetchone()
        return self._decode_row(row) if row is not None else None

    def meta_map(self, fact_ids: list[str] | tuple[str, ...]) -> dict[str, dict]:
        ids = list(dict.fromkeys(str(fid) for fid in fact_ids if fid and not str(fid).startswith("turn:")))
        if not ids:
            return {}
        ph = ",".join("?" for _ in ids)
        rows = self.store.conn.execute(
            f"SELECT * FROM memory_rules WHERE status != 'snapshot' AND id IN ({ph})",
            tuple(ids),
        ).fetchall()
        return {row["id"]: self._decode_row(row) for row in rows}

    def get_active_by_path(
        self,
        vfs_path: str,
        *,
        user_id: str = "default",
        agent_id: str | tuple[str, ...] | list[str] = "default",
        scope_key: str | None = None,
        scope_chain: ScopeChain | None = None,
    ) -> dict | None:
        _, norm = normalize_node_path(vfs_path)
        a_clause, a_args = _agent_sql(agent_id)
        if scope_key is not None:
            norm_scope = normalize_scope_key(scope_key)
            row = self.store.conn.execute(
                f"""SELECT * FROM memory_rules
                    WHERE user_id=? AND {a_clause} AND vfs_path=? AND scope_key=? AND status='active'
                    ORDER BY updated_at DESC LIMIT 1""",
                (user_id, *a_args, norm, norm_scope),
            ).fetchone()
            return self._decode_row(row) if row is not None else None

        rows = self.store.conn.execute(
            f"""SELECT * FROM memory_rules
                WHERE user_id=? AND {a_clause} AND vfs_path=? AND status='active'
                ORDER BY updated_at DESC""",
            (user_id, *a_args, norm),
        ).fetchall()
        if not rows:
            return None
        decoded = [self._decode_row(r) for r in rows]
        if scope_chain is not None:
            in_chain = [d for d in decoded if scope_chain.contains(d["scope_key"])]
            if not in_chain:
                return None
            in_chain.sort(key=lambda d: (scope_chain.rank(d["scope_key"]), -float(d["updated_at"])))
            return in_chain[0]
        return decoded[0]

    def list_path_facts(
        self,
        *,
        user_id: str = "default",
        agent_id: str | tuple[str, ...] | list[str] = "default",
        path_prefix: str = "/",
        kinds: tuple[str, ...] | None = None,
        scope_chain: ScopeChain | None = None,
        include_stale: bool = True,
        exact_paths: tuple[str, ...] | None = None,
        or_always_active: bool = False,
    ) -> list[dict]:
        norm_dir = normalize_dir_path(path_prefix)
        a_clause, a_args = _agent_sql(agent_id)
        clauses = ["user_id=?", a_clause, "status='active'", "vfs_path IS NOT NULL"]
        params: list = [user_id, *a_args]
        if exact_paths is not None or or_always_active:
            sub: list[str] = []
            if exact_paths:
                ph_p = ",".join("?" for _ in exact_paths)
                sub.append(f"vfs_path IN ({ph_p})")
                params.extend(exact_paths)
            if or_always_active:
                sub.append("always_active=1")
            if sub:
                clauses.append(f"({' OR '.join(sub)})")
            else:
                return []
        elif norm_dir != "/":
            clauses.append("(vfs_path LIKE ? OR parent_path = ?)")
            params.extend([f"{norm_dir}%", norm_dir])
        if kinds:
            ph = ",".join("?" for _ in kinds)
            clauses.append(f"kind IN ({ph})")
            params.extend(kinds)
        if not include_stale:
            clauses.append("staleness_status != 'stale'")
        rows = self.store.conn.execute(
            f"""SELECT * FROM memory_rules
                WHERE {' AND '.join(clauses)}
                ORDER BY vfs_path ASC, updated_at DESC""",
            tuple(params),
        ).fetchall()
        decoded = [self._decode_row(r) for r in rows]
        if scope_chain is None:
            return decoded

        # Filter to scopes in chain and resolve same-path / same-override_key by highest scope precedence
        in_chain = [d for d in decoded if scope_chain.contains(d["scope_key"])]
        in_chain.sort(key=lambda d: (scope_chain.rank(d["scope_key"]), d["vfs_path"] or "", -float(d["updated_at"])))
        seen_paths: set[str] = set()
        seen_overrides: set[str] = set()
        resolved: list[dict] = []
        for d in in_chain:
            vp = d["vfs_path"]
            ok = d.get("override_key") or ""
            if vp and vp in seen_paths:
                continue
            if ok and ok in seen_overrides:
                continue
            if vp:
                seen_paths.add(vp)
            if ok:
                seen_overrides.add(ok)
            d["scope_rank"] = scope_chain.rank(d["scope_key"])
            resolved.append(d)
        resolved.sort(key=lambda d: d["vfs_path"] or "")
        return resolved

    def list_snapshots(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        vfs_path: str | None = None,
        batch_id: str | None = None,
    ) -> list[dict]:
        clauses = ["user_id=?", "agent_id=?", "status='snapshot'"]
        params: list = [user_id, agent_id]
        if vfs_path:
            _, norm = normalize_node_path(vfs_path)
            clauses.append("vfs_path=?")
            params.append(norm)
        if batch_id:
            clauses.append("batch_id=?")
            params.append(batch_id)
        rows = self.store.conn.execute(
            f"SELECT * FROM memory_rules WHERE {' AND '.join(clauses)} ORDER BY created_at DESC",
            tuple(params),
        ).fetchall()
        out = []
        for r in rows:
            d = self._decode_row(r)
            d["snapshot_id"] = d["id"]
            d["fact_id"] = d.get("snapshot_of") or d["id"]
            d["content"] = d["plain"]
            out.append(d)
        return out

    def get_snapshot(self, snapshot_id: str, *, user_id: str = "default", agent_id: str = "default") -> dict | None:
        row = self.store.conn.execute(
            "SELECT * FROM memory_rules WHERE id=? AND user_id=? AND agent_id=? AND status='snapshot'",
            (snapshot_id, user_id, agent_id),
        ).fetchone()
        if row is None:
            return None
        d = self._decode_row(row)
        d["snapshot_id"] = d["id"]
        d["fact_id"] = d.get("snapshot_of") or d["id"]
        d["content"] = d["plain"]
        return d
