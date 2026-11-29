"""Runtime-state-backed TaskWorkspace, tool-call, core-profile, and compatibility helpers for RawFirstStore.

Stores ALL task workspace state, tool calls, and core profile snapshots inside the single
7th system table ``runtime_state`` (and buffered turns in ``raw_turns`` with ``status='buffered'``)
so the schema remains strictly 6 core tables + 1 runtime table (``raw-first-6+1-tables``).
"""
from __future__ import annotations

from hashlib import sha256
import json
import time
from typing import Any

from agentmem_core.storage.base import DEFAULT_SCOPE, RecallFilter
from agentmem_core.textutil import estimate_tokens, strip_step_tags


def _task_state_key(key: tuple[str, str, str, str]) -> tuple[str, str, str, str]:
    user_id, agent_id, session_id, task_id = key
    return user_id, agent_id, f"session:{session_id}", task_id


def _core_fingerprint(profile_text: str, procedural_rules: list[str]) -> str:
    from agentmem_core.assembler import render_prefix

    rendered = render_prefix({"core_profile": profile_text, "procedural_rules": procedural_rules})
    return sha256(rendered.encode("utf-8")).hexdigest()[:12]


class WorkspaceStateMixin:
    """Mixin adding TaskWorkspace, tool_call, core_snapshot & unified protocol helpers on 6+1 tables."""

    _NS_TASK = "working_task"
    _NS_ITEMS = "working_items"
    _NS_TOOLS = "tool_calls"
    _NS_CORE = "core_profile"
    _NS_META = "kv_meta"

    # ---- Generic KV metadata in runtime_state ----

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        data = self.get_runtime_state(self._NS_META, str(key), user_id="_sys", agent_id="_sys", scope_key="global")
        if data is None:
            return default
        return str(data.get("value")) if "value" in data else default

    def set_meta(self, key: str, value: str) -> None:
        self.set_runtime_state(
            self._NS_META,
            str(key),
            {"value": str(value)},
            user_id="_sys",
            agent_id="_sys",
            scope_key="global",
        )

    # ---- Core profile snapshot (replaces legacy core_profiles table) ----

    def set_core_snapshot(
        self,
        profile_text: str,
        procedural_rules: list[str] | tuple[str, ...],
        *,
        user_id: str = "default",
        agent_id: str = "default",
        updated_at: float | None = None,
    ) -> dict[str, Any]:
        rules = [str(r) for r in (procedural_rules or ())]
        text = str(profile_text or "")
        version = _core_fingerprint(text, rules)
        prev = self.get_runtime_state(self._NS_CORE, "snapshot", user_id=user_id, agent_id=agent_id, scope_key="user")
        if prev and prev.get("prefix_version") == version:
            return prev
        ts = time.time() if updated_at is None else float(updated_at)
        payload = {
            "core_profile": text,
            "procedural_rules": rules,
            "prefix_version": version,
            "updated_at": ts,
        }
        self.set_runtime_state(self._NS_CORE, "snapshot", payload, user_id=user_id, agent_id=agent_id, scope_key="user", now=ts)
        return payload

    def get_core_snapshot(self, user_id: str = "default", agent_id: str | tuple[str, ...] | list[str] = "default") -> dict[str, Any]:
        from agentmem_core.storage.raw_first import _agent_sql

        primary_aid = agent_id[0] if isinstance(agent_id, (tuple, list)) and agent_id else str(agent_id or "default")
        saved = self.get_runtime_state(self._NS_CORE, "snapshot", user_id=user_id, agent_id=primary_aid, scope_key="user")
        if saved is not None:
            return {
                "core_profile": str(saved.get("core_profile") or ""),
                "procedural_rules": list(saved.get("procedural_rules") or ()),
                "prefix_version": str(saved.get("prefix_version") or ""),
                "updated_at": float(saved.get("updated_at") or 0.0),
            }
        return {
            "core_profile": "",
            "procedural_rules": [],
            "prefix_version": "",
            "updated_at": 0.0,
        }

    # ---- Buffered turns & recent session turns (on raw_turns with status='buffered') ----

    def buffer_turn(
        self,
        text: str,
        timestamp: float | None = None,
        *,
        scope: tuple[str, str, str] = DEFAULT_SCOPE,
        role: str = "user",
        event_ts: float | None = None,
        speaker: str | None = None,
        mention_time: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        now = time.time() if timestamp is None else float(timestamp)
        ev = now if event_ts is None else float(event_ts)
        meta = dict(metadata or {})
        meta["extraction_state"] = "buffered"
        user_id, agent_id, session_id = scope
        with self.transaction():
            return self.append_raw_turn(
                text=text,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id or "default",
                role=role,
                speaker=speaker,
                event_ts=ev,
                ingest_ts=now,
                mention_time=ev if mention_time is None else float(mention_time),
                status="buffered",
                metadata=meta,
            )

    def get_recent_turns(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        limit: int = 20,
        include_buffered: bool = True,
    ) -> list[dict[str, Any]]:
        st_sql = "status IN ('active','buffered')" if include_buffered else "status='active'"
        rows = self.conn.execute(
            f"""SELECT * FROM raw_turns
                WHERE user_id=? AND agent_id=? AND session_id=? AND {st_sql}
                ORDER BY turn_id DESC LIMIT ?""",
            (user_id, agent_id, session_id, int(limit)),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in reversed(rows):
            d = dict(r)
            d["extraction_state"] = "buffered" if d.get("status") == "buffered" else "done"
            out.append(d)
        return out

    def commit_buffered_turns(self, turn_ids: list[int] | tuple[int, ...], *, scope: tuple[str, str, str]) -> int:
        clean = [int(t) for t in (turn_ids or ()) if int(t) > 0]
        if not clean:
            return 0
        from agentmem_core.textutil import tokenize_for_fts

        user_id, agent_id, session_id = scope
        ph = ",".join("?" for _ in clean)
        with self.transaction():
            rows = self.conn.execute(
                f"SELECT turn_id, text FROM raw_turns WHERE turn_id IN ({ph}) AND user_id=? AND agent_id=? AND session_id=? AND status='buffered'",
                (*clean, user_id, agent_id, session_id),
            ).fetchall()
            cur = self.conn.execute(
                f"""UPDATE raw_turns SET status='active'
                    WHERE turn_id IN ({ph}) AND user_id=? AND agent_id=? AND session_id=? AND status='buffered'""",
                (*clean, user_id, agent_id, session_id),
            )
            for r in rows:
                self.upsert_fts(f"turn:{int(r['turn_id'])}", "turn", user_id, agent_id, tokenize_for_fts(r["text"] or ""))
            return int(cur.rowcount)

    def entity_keys(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        query: str | None = None,
    ) -> list[str]:
        """Return known entity/name keys in scope for millisecond query routing."""
        from agentmem_core.extract import extract_facts

        keys: set[str] = set()
        r1 = self.conn.execute(
            "SELECT text, speaker FROM raw_turns WHERE user_id=? AND agent_id=? AND status='active' ORDER BY turn_id DESC LIMIT 200",
            (user_id, agent_id),
        ).fetchall()
        r2 = self.conn.execute(
            "SELECT plain FROM memory_rules WHERE user_id=? AND agent_id=? AND status='active' ORDER BY updated_at DESC LIMIT 200",
            (user_id, agent_id),
        ).fetchall()
        for row in r1:
            if row["speaker"]:
                keys.add(f"实体:{row['speaker']}")
            for fact in extract_facts(row["text"] or ""):
                keys.update(fact.get("zkeys") or ())
        for row in r2:
            for fact in extract_facts(row["plain"] or ""):
                keys.update(fact.get("zkeys") or ())
        r3 = self.conn.execute(
            """SELECT DISTINCT e.ident
               FROM exact_identifiers e
               JOIN memory_rules r ON e.memory_id = r.id
               WHERE r.user_id=? AND r.agent_id=? AND r.status='active' AND e.ident_type='entity_key'""",
            (user_id, agent_id),
        ).fetchall()
        for row in r3:
            if row["ident"]:
                keys.add(str(row["ident"]))
        _ = query
        return sorted(keys)

    # ---- TaskWorkspace persistence inside Table 7 (runtime_state) ----

    def create_task(self, key: tuple[str, str, str, str], goal: str, now: float, expires_at: float | None) -> bool:
        user_id, agent_id, skey, task_id = _task_state_key(key)
        existing = self.get_runtime_state(self._NS_TASK, task_id, user_id=user_id, agent_id=agent_id, scope_key=skey, now=now)
        if existing is not None:
            return False
        payload = {
            "user_id": key[0],
            "agent_id": key[1],
            "session_id": key[2],
            "task_id": key[3],
            "goal": str(goal),
            "status": "active",
            "checkpoint": {},
            "created_at": float(now),
            "updated_at": float(now),
            "expires_at": float(expires_at) if expires_at is not None else None,
        }
        self.set_runtime_state(
            self._NS_TASK,
            task_id,
            payload,
            user_id=user_id,
            agent_id=agent_id,
            scope_key=skey,
            expires_at=expires_at,
            now=now,
        )
        return True

    def task(self, key: tuple[str, str, str, str]) -> dict[str, Any] | None:
        user_id, agent_id, skey, task_id = _task_state_key(key)
        # Pass now=0 so TaskWorkspace._task() performs explicit expires_at check against engine clock
        row = self.conn.execute(
            """SELECT payload_json FROM runtime_state
               WHERE namespace=? AND state_key=? AND user_id=? AND agent_id=? AND scope_key=?""",
            (self._NS_TASK, task_id, user_id, agent_id, skey),
        ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["payload_json"])
        except Exception:
            return None

    def set_task_state(self, key: tuple[str, str, str, str], status: str, checkpoint: dict[str, Any], now: float) -> None:
        user_id, agent_id, skey, task_id = _task_state_key(key)
        cur = self.task(key)
        if cur is None:
            return
        cur["status"] = str(status)
        cur["checkpoint"] = dict(checkpoint or {})
        cur["updated_at"] = float(now)
        self.set_runtime_state(
            self._NS_TASK,
            task_id,
            cur,
            user_id=user_id,
            agent_id=agent_id,
            scope_key=skey,
            expires_at=cur.get("expires_at"),
            now=now,
        )

    def _load_task_items_raw(self, key: tuple[str, str, str, str]) -> list[dict[str, Any]]:
        user_id, agent_id, skey, task_id = _task_state_key(key)
        row = self.conn.execute(
            """SELECT payload_json FROM runtime_state
               WHERE namespace=? AND state_key=? AND user_id=? AND agent_id=? AND scope_key=?""",
            (self._NS_ITEMS, task_id, user_id, agent_id, skey),
        ).fetchone()
        if row is None:
            return []
        try:
            data = json.loads(row["payload_json"] or "{}")
            items = data.get("items") or []
            return list(items) if isinstance(items, list) else []
        except Exception:
            return []

    def _save_task_items_raw(self, key: tuple[str, str, str, str], items: list[dict[str, Any]], now: float) -> None:
        user_id, agent_id, skey, task_id = _task_state_key(key)
        self.set_runtime_state(
            self._NS_ITEMS,
            task_id,
            {"items": items},
            user_id=user_id,
            agent_id=agent_id,
            scope_key=skey,
            now=now,
        )

    def insert_task_item(
        self,
        key: tuple[str, str, str, str],
        item_id: str,
        kind: str,
        content: str,
        refs: list[dict[str, Any]],
        now: float,
    ) -> None:
        items = self._load_task_items_raw(key)
        items.append({
            "user_id": key[0],
            "agent_id": key[1],
            "session_id": key[2],
            "task_id": key[3],
            "item_id": str(item_id),
            "item_type": str(kind),
            "content": str(content),
            "source_refs": list(refs or ()),
            "verifier_ref": None,
            "support_turn_id": None,
            "support_fact_id": None,
            "verification_status": "unverified",
            "promoted_fact_id": None,
            "created_at": float(now),
        })
        self._save_task_items_raw(key, items, now)

    def task_item(self, key: tuple[str, str, str, str], item_id: str) -> dict[str, Any] | None:
        for item in self._load_task_items_raw(key):
            if item.get("item_id") == item_id:
                return dict(item)
        return None

    def task_items(self, key: tuple[str, str, str, str], *, limit: int | None = None, as_of: float | None = None) -> list[dict[str, Any]]:
        items = self._load_task_items_raw(key)
        if limit is not None:
            items = list(reversed(items))[: int(limit)]
        scope = key[:3]
        out: list[dict[str, Any]] = []
        for raw in items:
            item = dict(raw)
            if as_of is not None:
                support_ok = 1
                sfid = item.get("support_fact_id")
                stid = item.get("support_turn_id")
                if sfid is not None:
                    f = self.get_line(sfid, scope=scope)
                    if (
                        f is None
                        or f.get("status") != "active"
                        or (f.get("expires_at") is not None and float(f["expires_at"]) <= float(as_of))
                        or (f.get("valid_from") is not None and float(f["valid_from"]) > float(as_of))
                    ):
                        support_ok = 0
                elif stid is not None:
                    trows = self.get_turn_window([int(stid)], 0, scope[0], scope[1], session_id=scope[2])
                    if not trows or int(stid) in self.inactive_temporary_sources([int(stid)], scope=scope, as_of=float(as_of), include_superseded=True):
                        support_ok = 0
                item["support_current"] = support_ok
            out.append(item)
        return out

    def verify_task_item(
        self,
        key: tuple[str, str, str, str],
        item_id: str,
        status: str,
        verifier: dict[str, Any] | None,
        support_turn: int | None,
        support_fact: str | None,
    ) -> None:
        items = self._load_task_items_raw(key)
        for item in items:
            if item.get("item_id") == item_id:
                item["verification_status"] = str(status)
                item["verifier_ref"] = verifier
                item["support_turn_id"] = support_turn
                item["support_fact_id"] = support_fact
                break
        self._save_task_items_raw(key, items, time.time())

    def promote_task_item(self, key: tuple[str, str, str, str], item_id: str, fact_id: str) -> None:
        items = self._load_task_items_raw(key)
        for item in items:
            if item.get("item_id") == item_id:
                item["promoted_fact_id"] = str(fact_id)
                break
        self._save_task_items_raw(key, items, time.time())

    # ---- Tool call ledger inside Table 7 (runtime_state) ----

    def record_tool_call(
        self,
        scope: tuple[str, str, str],
        tool_call_id: str,
        trigger_text: str,
        technique: str,
        success: bool,
        source_turn_ids: list[int] | tuple[int, ...] = (),
        derived_from_ids: list[str] | tuple[str, ...] = (),
        created_at: float | None = None,
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        user_id, agent_id, session_id = scope
        now = time.time() if created_at is None else float(created_at)
        data = self.get_runtime_state(self._NS_TOOLS, "log", user_id=user_id, agent_id=agent_id, scope_key="user") or {"seq": 0, "calls": []}
        calls: list[dict[str, Any]] = list(data.get("calls") or ())
        for existing in calls:
            if existing.get("tool_call_id") == tool_call_id:
                return dict(existing)
        seq = int(data.get("seq") or 0) + 1
        rec = {
            "seq": seq,
            "user_id": user_id,
            "agent_id": agent_id,
            "session_id": session_id or "default",
            "tool_call_id": str(tool_call_id),
            "trigger_text": str(trigger_text or ""),
            "technique": str(technique or ""),
            "success": bool(success),
            "source_turn_ids": [int(t) for t in (source_turn_ids or ())],
            "derived_from_ids": [str(f) for f in (derived_from_ids or ())],
            "task_id": task_id,
            "created_at": now,
        }
        calls.append(rec)
        self.set_runtime_state(self._NS_TOOLS, "log", {"seq": seq, "calls": calls}, user_id=user_id, agent_id=agent_id, scope_key="user", now=now)
        return rec

    def tool_calls(
        self,
        scope: tuple[str, str, str | None],
        *,
        call_id: str | None = None,
        after_seq: int = 0,
    ) -> list[dict[str, Any]]:
        user_id, agent_id, session_id = scope
        data = self.get_runtime_state(self._NS_TOOLS, "log", user_id=user_id, agent_id=agent_id, scope_key="user") or {}
        out: list[dict[str, Any]] = []
        for rec in data.get("calls") or ():
            if session_id is not None and rec.get("session_id") != session_id:
                continue
            if call_id is not None and rec.get("tool_call_id") != call_id:
                continue
            if int(rec.get("seq", 0)) <= int(after_seq):
                continue
            out.append(dict(rec))
        return out

    # ---- Temporary source deadline helper (for TaskWorkspace.commit_task) ----

    def temporary_source_deadline(
        self,
        turn_ids: list[int] | tuple[int, ...],
        *,
        scope: tuple[str, str, str | None],
        as_of: float | None = None,
    ) -> float | None:
        clean = [int(t) for t in (turn_ids or ()) if int(t) > 0]
        if not clean:
            return None
        user_id, agent_id, session_id = scope
        trows = self.raw_turns_by_ids(clean, user_id=user_id, agent_id=agent_id, session_id=session_id)
        deadlines: list[float] = []
        for r in trows:
            if r.get("expires_at") is not None:
                deadlines.append(float(r["expires_at"]))
        fmap = self.facts_for_turn_ids(clean, user_id=user_id, agent_id=agent_id, session_id=session_id)
        fids = [fid for ids in fmap.values() for fid in ids]
        for f in self.rules_by_ids(fids, scope=scope):
            if f.get("expires_at") is not None:
                deadlines.append(float(f["expires_at"]))
        return min(deadlines) if deadlines else None

    # ---- Unified protocol compatibility helpers over memory_rules + raw_turns ----

    def fetch_raw_window(
        self,
        turn_ids: list[int] | tuple[int, ...],
        window: int = 1,
        user_id: str = "default",
        agent_id: str = "default",
        *,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.get_turn_window(turn_ids, window, user_id=user_id, agent_id=agent_id, session_id=session_id)

    def facts_by_ids(self, fact_ids: list[str] | tuple[str, ...], *, scope: tuple[str, str, str | None] = DEFAULT_SCOPE) -> list[dict[str, Any]]:
        return self.rules_by_ids(fact_ids, scope=scope)

    def recall_facts_by_ids(self, fact_ids: list[str] | tuple[str, ...], *, scope: tuple[str, str, str | None] = DEFAULT_SCOPE) -> list[dict[str, Any]]:
        return self.rules_by_ids(fact_ids, scope=scope)

    def increment_hit_counts(self, fact_ids: list[str] | tuple[str, ...], accessed_at: float | None = None) -> None:
        clean = [str(f) for f in (fact_ids or ()) if f and not str(f).startswith("turn:")]
        if not clean:
            return
        now = time.time() if accessed_at is None else float(accessed_at)
        ph = ",".join("?" for _ in clean)
        with self.transaction():
            self.conn.execute(
                f"UPDATE memory_rules SET hit_count = hit_count + 1, updated_at = CASE WHEN updated_at < ? THEN ? ELSE updated_at END WHERE id IN ({ph})",
                (now, now, *clean),
            )

    def delete_fact(
        self,
        fact_id: str,
        *,
        hard: bool = False,
        scope: tuple[str, str, str | None] = DEFAULT_SCOPE,
        timestamp: float | None = None,
    ) -> bool:
        user_id, agent_id, session_id = scope
        target = self.get_line(fact_id, scope=scope, include_deleted=True)
        if target is None:
            return False
        now = time.time() if timestamp is None else float(timestamp)
        with self.transaction():
            if hard:
                root_id = target.get("root_fact_id") or fact_id
                is_root = target.get("root_fact_id") in (None, "", fact_id)
                if is_root:
                    if session_id is not None:
                        chain_rows = self.conn.execute(
                            "SELECT id FROM memory_rules WHERE (id=? OR root_fact_id=?) AND user_id=? AND agent_id=? AND session_id=?",
                            (fact_id, root_id, user_id, agent_id, session_id),
                        ).fetchall()
                    else:
                        chain_rows = self.conn.execute(
                            "SELECT id FROM memory_rules WHERE (id=? OR root_fact_id=?) AND user_id=? AND agent_id=?",
                            (fact_id, root_id, user_id, agent_id),
                        ).fetchall()
                    del_ids = [str(r["id"]) for r in chain_rows]
                else:
                    del_ids = [fact_id]
                if not del_ids:
                    return False
                ph = ",".join("?" for _ in del_ids)
                self.conn.execute(f"DELETE FROM memory_rules WHERE id IN ({ph})", del_ids)
                for did in del_ids:
                    self.delete_fts(did)
                    self.delete_vector(did)
                    self.conn.execute("DELETE FROM exact_identifiers WHERE memory_id=?", (did,))
                    self.conn.execute("DELETE FROM fact_code_anchors WHERE fact_id=?", (did,))
            else:
                if session_id is not None:
                    cur = self.conn.execute(
                        "UPDATE memory_rules SET status='deleted', valid_until=COALESCE(valid_until, ?), updated_at=? WHERE id=? AND user_id=? AND agent_id=? AND session_id=? AND status!='deleted'",
                        (now, now, fact_id, user_id, agent_id, session_id),
                    )
                else:
                    cur = self.conn.execute(
                        "UPDATE memory_rules SET status='deleted', valid_until=COALESCE(valid_until, ?), updated_at=? WHERE id=? AND user_id=? AND agent_id=? AND status!='deleted'",
                        (now, now, fact_id, user_id, agent_id),
                    )
                if cur.rowcount == 0:
                    return False
                self.delete_fts(fact_id)
                self.delete_vector(fact_id)
            # Mark any derived observations depending on this fact as stale
            obs_rows = self.conn.execute(
                "SELECT id, derived_from_ids FROM memory_rules WHERE user_id=? AND agent_id=? AND status='active' AND memory_type='observation'",
                (user_id, agent_id),
            ).fetchall()
            for orow in obs_rows:
                try:
                    dids = json.loads(orow["derived_from_ids"] or "[]")
                except Exception:
                    dids = []
                if fact_id in dids or (target.get("root_fact_id") and target["root_fact_id"] in dids):
                    self.conn.execute(
                        "UPDATE memory_rules SET is_stale=1, staleness_status='stale', stale_reason='source_deleted', updated_at=? WHERE id=?",
                        (now, orow["id"]),
                    )
        return True

    def supersede_fact(
        self,
        old_fact_id: str,
        *,
        plain: str,
        formatted: str = "",
        ingest_time: float | None = None,
        event_time_start: float | None = None,
        scope: tuple[str, str, str | None] = DEFAULT_SCOPE,
        current_turn_id: int | None = None,
        **extra: Any,
    ) -> str | None:
        prev = self.get_line(old_fact_id, scope=scope)
        if prev is None:
            return None
        now = time.time() if ingest_time is None else float(ingest_time)
        ev_ts = now if event_time_start is None else float(event_time_start)
        root_id = prev.get("root_fact_id") or old_fact_id
        user_id, agent_id, session_id = scope
        eff_sess = session_id or prev.get("session_id") or "default"
        src_turns = [int(current_turn_id)] if current_turn_id is not None else list(prev.get("source_turn_ids") or ())
        with self.transaction():
            rec = self.insert_rule(
                plain=plain,
                title=extra.get("title") or prev.get("title") or plain[:64],
                kind=extra.get("kind") or prev.get("kind") or "world",
                memory_type=extra.get("memory_type") or prev.get("memory_type") or "fact",
                epistemic_scope=extra.get("epistemic_scope") or prev.get("epistemic_scope") or "world",
                user_id=user_id,
                agent_id=agent_id,
                session_id=eff_sess,
                scope_key=extra.get("scope_key") or prev.get("scope_key") or f"user:{user_id}",
                override_key=extra.get("override_key") or prev.get("override_key") or "",
                vfs_path=extra.get("vfs_path") or prev.get("vfs_path"),
                version=int(prev.get("version") or 1) + 1,
                ingest_time=now,
                event_time_start=ev_ts,
                source_turn_ids=src_turns,
                root_fact_id=root_id,
                supersedes_id=old_fact_id,
                valid_from=extra.get("valid_from"),
                expires_at=extra.get("expires_at"),
                zkeys=extra.get("zkeys") or prev.get("zkeys") or (),
            )
            new_id = rec["id"] if isinstance(rec, dict) else str(rec)
            self.conn.execute(
                "UPDATE memory_rules SET status='superseded', superseded_by=?, valid_until=?, updated_at=? WHERE id=?",
                (new_id, ev_ts, now, old_fact_id),
            )
        return new_id

    def get_fact_chain(self, fact_id: str, *, user_id: str = "default", agent_id: str = "default") -> list[dict[str, Any]]:
        row = self.get_line(fact_id, scope=(user_id, agent_id, None), include_deleted=True)
        if row is None:
            return []
        root_id = row.get("root_fact_id") or fact_id
        rows = self.conn.execute(
            """SELECT * FROM memory_rules
               WHERE user_id=? AND agent_id=? AND (id=? OR root_fact_id=?)
               ORDER BY ingest_time ASC, id ASC""",
            (user_id, agent_id, root_id, root_id),
        ).fetchall()
        from agentmem_core.storage.raw_first import _hydrate_rule

        return [_hydrate_rule(r) for r in rows]

    def insert_observation(
        self,
        plain: str,
        *,
        derived_from_ids: list[str] | tuple[str, ...] = (),
        derived_from_fact_ids: list[str] | tuple[str, ...] = (),
        source_turn_ids: list[int] | tuple[int, ...] = (),
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        confidence: float = 0.85,
        timestamp: float | None = None,
        scope_key: str | None = None,
    ) -> str:
        now = time.time() if timestamp is None else float(timestamp)
        merged_derived = list(dict.fromkeys([*(derived_from_ids or ()), *(derived_from_fact_ids or ())]))
        with self.transaction():
            rec = self.insert_rule(
                plain=plain,
                title=f"Observation: {plain[:48]}",
                kind="belief",
                memory_type="observation",
                epistemic_scope="observation",
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                scope_key=scope_key or f"user:{user_id}",
                confidence=confidence,
                ingest_time=now,
                event_time_start=now,
                source_turn_ids=list(source_turn_ids or ()),
                derived_from_ids=merged_derived,
            )
        return rec["id"] if isinstance(rec, dict) else str(rec)

    def archive_cold(
        self,
        scope: tuple[str, str, str | None] = DEFAULT_SCOPE,
        *,
        now: float | None = None,
        half_life_days: float = 30.0,
        inactive_days: float = 90.0,
        superseded_days: float = 30.0,
    ) -> list[str]:
        eff_now = time.time() if now is None else float(now)
        user_id, agent_id, session_id = scope
        rows = self.snapshot(scope=scope, include_superseded=True, include_cold=False, include_derived=True)
        archived: list[str] = []
        with self.transaction():
            for row in rows:
                fid = row["id"]
                if row.get("is_constraint") or row.get("memory_type") == "procedural":
                    continue
                if row.get("memory_type") == "observation" and float(row.get("confidence") or 0.0) >= 0.8 and not row.get("is_stale"):
                    continue
                expired = row.get("expires_at") is not None and float(row["expires_at"]) <= eff_now
                age_days = max(0.0, (eff_now - float(row.get("updated_at") or row.get("ingest_time") or 0.0)) / 86400.0)
                stale_superseded = row.get("status") == "superseded" and age_days >= float(superseded_days)
                stale_inactive = age_days >= float(inactive_days) and int(row.get("hit_count") or 0) == 0
                if expired or stale_superseded or stale_inactive:
                    self.conn.execute("UPDATE memory_rules SET tier='cold', updated_at=? WHERE id=?", (eff_now, fid))
                    archived.append(fid)
        return archived

    def _apply_recall_filter(self, rows: list[dict[str, Any]], filters: RecallFilter | None, *, include_cold: bool = False) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            if not include_cold and r.get("tier") == "cold":
                continue
            if r.get("is_stale") and r.get("memory_type") == "observation":
                continue
            if filters is not None and not filters.matches(r):
                continue
            out.append(r)
        return out

    def search_lexical(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        include_cold: bool = False,
        filters: RecallFilter | None = None,
        top_n: int = 30,
        ids_only: bool = False,
        **_ignored,
    ) -> list[dict[str, Any]]:
        rows = self.search_rules_fts(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_superseded,
            include_cold=include_cold,
            top_n=max(int(top_n) * 2, 40),
        )
        filtered = self._apply_recall_filter(rows, filters, include_cold=include_cold)[: int(top_n)]
        return [{"id": r["id"], "score": r.get("bm25_score", 0.0)} for r in filtered] if ids_only else filtered

    def search_bm25(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        return self.search_lexical(query, **kwargs)

    def search_vector_topk(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        include_cold: bool = False,
        filters: RecallFilter | None = None,
        top_n: int = 30,
        ids_only: bool = False,
        **_ignored,
    ) -> list[dict[str, Any]]:
        if not query or not str(query).strip() or self.embedder is None:
            return []
        from agentmem_core.embeddings import encode_query_vector

        qv = encode_query_vector(self.embedder, str(query))
        scored = self.search_vectors_by_type(
            qv,
            doc_type="rule",
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            model_name=getattr(self.embedder, "model_name", ""),
            top_n=max(int(top_n) * 2, 40),
        )
        if not scored:
            return []
        rmap = {r["id"]: r for r in self.rules_by_ids([d for d, *_ in scored], scope=(user_id, agent_id, session_id))}
        rows: list[dict[str, Any]] = []
        for did, sim, _, _ in scored:
            r = rmap.get(did)
            if r is None:
                continue
            if not include_superseded and r.get("status") != "active":
                continue
            r["vector_score"] = sim
            rows.append(r)
        filtered = self._apply_recall_filter(rows, filters, include_cold=include_cold)[: int(top_n)]
        return [{"id": r["id"], "score": r.get("vector_score", 0.0)} for r in filtered] if ids_only else filtered

    search_vector = search_vector_topk

    def search_entity_inverted(
        self,
        entities: list[str] | tuple[str, ...],
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        include_superseded: bool = False,
        include_cold: bool = False,
        filters: RecallFilter | None = None,
        top_n: int = 30,
        ids_only: bool = False,
        **_ignored,
    ) -> list[dict[str, Any]]:
        from agentmem_core.storage.base import key_type
        from agentmem_core.textutil import normalize_entity

        norms = list(dict.fromkeys(
            normalize_entity(str(e))
            for e in (entities or ())
            if str(e).strip() and key_type(str(e)) == "entity"
        ))
        norms = [n for n in norms if n]
        if not norms:
            return []
        query_norms = list(dict.fromkeys([*(f"ent:{n}" for n in norms), *norms]))
        matched = self.search_rule_identifiers(
            query_norms,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_superseded,
            ident_types=("entity_key", "code_symbol", "project_token", "error_code"),
            top_n=max(int(top_n) * 2, 40),
        )
        if not matched:
            all_rows = self.snapshot(
                scope=(user_id, agent_id, session_id),
                include_superseded=include_superseded,
                include_cold=include_cold,
                include_derived=True,
            )
            for r in all_rows:
                hay = (r.get("plain") or "").casefold()
                if any(n in hay for n in norms):
                    matched.append(r)
        filtered = self._apply_recall_filter(matched, filters, include_cold=include_cold)[: int(top_n)]
        return [{"id": r["id"]} for r in filtered] if ids_only else filtered

    def search_temporal_range(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        include_superseded: bool | None = None,
        include_cold: bool = False,
        filters: RecallFilter | None = None,
        top_n: int = 30,
        ids_only: bool = False,
        **_ignored,
    ) -> list[dict[str, Any]]:
        inc_sup = True if (include_superseded is None and (start_ts is not None or end_ts is not None)) else bool(include_superseded)
        rows = self.snapshot(
            scope=(user_id, agent_id, session_id),
            include_superseded=inc_sup,
            include_cold=include_cold,
            include_derived=True,
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            ts = float(r.get("event_time_start") or 0.0)
            if start_ts is not None and ts < float(start_ts):
                continue
            if end_ts is not None and ts >= float(end_ts):
                continue
            out.append(r)
        filtered = self._apply_recall_filter(out, filters, include_cold=include_cold)[: int(top_n)]
        return [{"id": r["id"]} for r in filtered] if ids_only else filtered

    search_temporal = search_temporal_range

    search_temporal = search_temporal_range

    def history_tokens(self, *, user_id: str | None = None, agent_id: str | None = None) -> int:
        if user_id is not None and agent_id is not None:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(token_count), 0) AS n FROM raw_turns WHERE user_id=? AND agent_id=? AND status!='deleted'",
                (user_id, agent_id),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT COALESCE(SUM(token_count), 0) AS n FROM raw_turns WHERE status!='deleted'"
            ).fetchone()
        return int(row["n"] if row else 0)

    def merge_line_mentions(self, fact_id: str, extra_zkeys=(), *, turn_id: int | None = None, timestamp: float | None = None) -> bool:
        row = self.conn.execute(
            "SELECT source_turn_ids, mention_count FROM memory_rules WHERE id=?",
            (fact_id,),
        ).fetchone()
        if row is None:
            return False
        try:
            turns = list(json.loads(row["source_turn_ids"] or "[]"))
        except Exception:
            turns = []
        if turn_id is not None and int(turn_id) not in turns:
            turns.append(int(turn_id))
        now = time.time() if timestamp is None else float(timestamp)
        self.conn.execute(
            "UPDATE memory_rules SET source_turn_ids=?, mention_count=mention_count+1, updated_at=? WHERE id=?",
            (json.dumps(turns), now, fact_id),
        )
        return True

    def search_turn_anchors(self, *args, **kwargs):
        return [], []
