"""Lossless migration tool converting legacy v1 (27-table) SQLite DBs to the unified 6+1 Raw-First schema."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from agentmem_core.storage.raw_first import RawFirstStore, open_raw_first_store


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def _decode_json(val: Any, default: Any):
    if val is None or val == "":
        return default
    if not isinstance(val, str):
        return val
    try:
        return json.loads(val)
    except Exception:
        return default


def migrate_v1_to_raw_first(
    source_db: str | Path,
    target_db: str | Path,
    *,
    embedder=None,
) -> dict[str, Any]:
    """Migrate a legacy v1 SQLite database into a fresh 6+1 table Raw-First store.

    Preserves raw turns, facts/rules/observations/procedures, code anchors, working tasks & items,
    tool call logs, and core profile snapshots without modifying ``source_db``.
    """
    src_path = Path(source_db).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"source v1 SQLite database not found: {src_path}")

    src = sqlite3.connect(str(src_path))
    src.row_factory = sqlite3.Row
    counts: dict[str, int] = {
        "turns_migrated": 0,
        "facts_migrated": 0,
        "anchors_migrated": 0,
        "tasks_migrated": 0,
        "task_items_migrated": 0,
        "tool_calls_migrated": 0,
        "core_profiles_migrated": 0,
    }
    try:
        target = open_raw_first_store(str(target_db), embedder=embedder)
        with closing(target):
            turn_id_map: dict[int, int] = {}
            fact_id_map: dict[str, str] = {}

            # 1. raw_turns -> Table 1 (+ FTS5, vectors, exact_identifiers), idempotent by idempotency_key
            if _table_exists(src, "raw_turns"):
                src_cols = {r[1] for r in src.execute("PRAGMA table_info(raw_turns)").fetchall()}
                rows = src.execute("SELECT * FROM raw_turns ORDER BY turn_id ASC").fetchall()
                with target.transaction():
                    for row in rows:
                        r = dict(row)
                        old_tid = int(r["turn_id"])
                        idem = f"v1_turn:{old_tid}"
                        existing = target.conn.execute(
                            "SELECT turn_id FROM raw_turns WHERE idempotency_key=? LIMIT 1",
                            (idem,),
                        ).fetchone()
                        if existing is not None:
                            turn_id_map[old_tid] = int(existing["turn_id"])
                            continue
                        text = str(r.get("text") or "")
                        user_id = str(r.get("user_id") or "default")
                        agent_id = str(r.get("agent_id") or "default")
                        session_id = str(r.get("session_id") or "default")
                        ev_ts = float(r.get("event_ts") or r.get("ingest_ts") or time.time())
                        in_ts = float(r.get("ingest_ts") or ev_ts)
                        ext_state = str(r.get("extraction_state") or "done") if "extraction_state" in src_cols else "done"
                        status = "buffered" if ext_state == "buffered" else str(r.get("status") or "active")
                        new_tid = target.append_raw_turn(
                            text=text,
                            user_id=user_id,
                            agent_id=agent_id,
                            session_id=session_id,
                            role=str(r.get("role") or "user"),
                            speaker=r.get("speaker"),
                            event_ts=ev_ts,
                            ingest_ts=in_ts,
                            mention_time=float(r["mention_time"]) if r.get("mention_time") is not None else ev_ts,
                            status=status,
                            scope_key=str(r.get("scope_key") or f"user:{user_id}"),
                            idempotency_key=idem,
                            metadata={"migrated_from_turn_id": old_tid},
                        )
                        turn_id_map[old_tid] = new_tid
                        counts["turns_migrated"] += 1

            # 2. facts (or memory_rules) -> Table 2 (+ FTS5, vectors, exact_identifiers), idempotent by rule_id
            fact_table = "facts" if _table_exists(src, "facts") else ("memory_rules" if _table_exists(src, "memory_rules") else None)
            if fact_table:
                rows = src.execute(f"SELECT * FROM {fact_table} ORDER BY ingest_time ASC, id ASC").fetchall()
                for row in rows:
                    r = dict(row)
                    old_fid = str(r["id"])
                    if r.get("status") == "deleted":
                        continue
                    user_id = str(r.get("user_id") or "default")
                    agent_id = str(r.get("agent_id") or "default")
                    session_id = str(r.get("session_id") or "default")
                    plain = str(r.get("plain") or r.get("formatted") or "").strip()
                    if not plain:
                        continue
                    raw_turns = _decode_json(r.get("source_turn_ids"), [])
                    mapped_turns = [turn_id_map.get(int(t), int(t)) for t in raw_turns if str(t).isdigit()]
                    mem_type = str(r.get("memory_type") or "fact")
                    ep_scope = str(r.get("epistemic_scope") or ("procedural" if mem_type == "procedural" else "world"))
                    kind = "rule" if mem_type == "procedural" else ("belief" if mem_type == "observation" else "world")
                    ingest_t = float(r.get("ingest_time") or time.time())
                    ev_t = float(r.get("event_time_start") or ingest_t)
                    tc_ids = _decode_json(r.get("tool_call_ids"), [])
                    st = str(r.get("status") or "active")
                    with target.transaction():
                        rec = target.insert_rule(
                            rule_id=old_fid,
                            plain=plain,
                            title=str(r.get("title") or plain[:64]),
                            kind=kind,
                            memory_type=mem_type,
                            epistemic_scope=ep_scope,
                            user_id=user_id,
                            agent_id=agent_id,
                            session_id=session_id,
                            scope_key=str(r.get("scope_key") or f"user:{user_id}"),
                            vfs_path=r.get("vfs_path"),
                            trigger_text=str(r.get("trigger_text") or ""),
                            confidence=float(r.get("confidence") if r.get("confidence") is not None else 0.85),
                            is_constraint=bool(r.get("is_constraint")),
                            always_active=bool(r.get("always_active")),
                            status=st,
                            ingest_time=ingest_t,
                            event_time_start=ev_t,
                            source_turn_ids=mapped_turns,
                            derived_from_ids=[fact_id_map.get(str(d), str(d)) for d in _decode_json(r.get("derived_from_ids"), [])],
                            tool_call_ids=tc_ids,
                            root_fact_id=fact_id_map.get(str(r["root_fact_id"]), str(r["root_fact_id"])) if r.get("root_fact_id") else None,
                            supersedes_id=fact_id_map.get(str(r["supersedes_id"]), str(r["supersedes_id"])) if r.get("supersedes_id") else None,
                            valid_from=float(r["valid_from"]) if r.get("valid_from") is not None else None,
                            valid_until=float(r["valid_until"]) if r.get("valid_until") is not None else None,
                            expires_at=float(r["expires_at"]) if r.get("expires_at") is not None else None,
                        )
                        new_fid = rec["id"]
                        fact_id_map[old_fid] = new_fid
                        tier = str(r.get("tier") or "hot")
                        hits = int(r.get("hit_count") or 0)
                        succ = int(r.get("success_count") or 0)
                        stale = int(bool(r.get("is_stale")))
                        target.conn.execute(
                            "UPDATE memory_rules SET status=?, tier=?, hit_count=?, success_count=?, is_stale=? WHERE id=?",
                            (st, tier, hits, succ, stale, new_fid),
                        )
                    counts["facts_migrated"] += 1

            # 3. fact_code_anchors -> Table 6
            if _table_exists(src, "fact_code_anchors"):
                rows = src.execute("SELECT * FROM fact_code_anchors").fetchall()
                with target.transaction():
                    for row in rows:
                        r = dict(row)
                        fid = fact_id_map.get(str(r["fact_id"]), str(r["fact_id"]))
                        target.conn.execute(
                            """INSERT OR IGNORE INTO fact_code_anchors(
                                   anchor_id, fact_id, user_id, agent_id, scope_key, anchor_type,
                                   file_path, symbol_name, line_start, line_end, content_hash,
                                   version_spec, commit_sha, status, created_at, verified_at
                               ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (
                                r["anchor_id"],
                                fid,
                                r["user_id"],
                                r["agent_id"],
                                r.get("scope_key") or "global",
                                r["anchor_type"],
                                r["file_path"],
                                r.get("symbol_name") or "",
                                r.get("line_start"),
                                r.get("line_end"),
                                r.get("content_hash") or "",
                                r.get("version_spec") or "",
                                r.get("commit_sha") or "",
                                r.get("status") or "fresh",
                                float(r.get("created_at") or time.time()),
                                float(r.get("verified_at") or time.time()),
                            ),
                        )
                        counts["anchors_migrated"] += 1

            # 4. working_tasks & working_items -> Table 7 (runtime_state)
            if _table_exists(src, "working_tasks"):
                for row in src.execute("SELECT * FROM working_tasks").fetchall():
                    r = dict(row)
                    key = (r["user_id"], r["agent_id"], r["session_id"], r["task_id"])
                    target.create_task(key, r["goal"], float(r["created_at"]), r.get("expires_at"))
                    target.set_task_state(key, r["status"], _decode_json(r.get("checkpoint_json"), {}), float(r["updated_at"]))
                    counts["tasks_migrated"] += 1
            if _table_exists(src, "working_items"):
                for row in src.execute("SELECT * FROM working_items ORDER BY created_at ASC").fetchall():
                    r = dict(row)
                    key = (r["user_id"], r["agent_id"], r["session_id"], r["task_id"])
                    if any(it.get("item_id") == r["item_id"] for it in target.task_items(key, limit=1000)):
                        continue
                    target.insert_task_item(
                        key,
                        r["item_id"],
                        r["item_type"],
                        r["content"],
                        _decode_json(r.get("source_refs_json"), []),
                        float(r["created_at"]),
                    )
                    if r.get("verification_status") and r["verification_status"] != "unverified":
                        st_id = r.get("support_turn_id")
                        sf_id = r.get("support_fact_id")
                        target.verify_task_item(
                            key,
                            r["item_id"],
                            r["verification_status"],
                            _decode_json(r.get("verifier_ref_json"), None),
                            turn_id_map.get(int(st_id), int(st_id)) if st_id is not None else None,
                            fact_id_map.get(str(sf_id), str(sf_id)) if sf_id is not None else None,
                        )
                    if r.get("promoted_fact_id"):
                        pf = fact_id_map.get(str(r["promoted_fact_id"]), str(r["promoted_fact_id"]))
                        target.promote_task_item(key, r["item_id"], pf)
                    counts["task_items_migrated"] += 1

            # 5. tool_calls -> Table 7 (runtime_state), idempotent by tool_call_id
            if _table_exists(src, "tool_calls"):
                for row in src.execute("SELECT * FROM tool_calls ORDER BY seq ASC").fetchall():
                    r = dict(row)
                    scope_tc = (r["user_id"], r["agent_id"], r["session_id"])
                    if target.tool_calls((r["user_id"], r["agent_id"], None), call_id=r["tool_call_id"]):
                        continue
                    stids = [turn_id_map.get(int(t), int(t)) for t in _decode_json(r.get("source_turn_ids"), []) if str(t).isdigit()]
                    dids = [fact_id_map.get(str(f), str(f)) for f in _decode_json(r.get("derived_from_ids"), [])]
                    target.record_tool_call(
                        scope_tc,
                        tool_call_id=r["tool_call_id"],
                        trigger_text=r.get("trigger_text") or "",
                        technique=r.get("technique") or "",
                        success=bool(r.get("success")),
                        source_turn_ids=stids,
                        derived_from_ids=dids,
                        created_at=float(r.get("created_at") or time.time()),
                        task_id=r.get("task_id"),
                    )
                    counts["tool_calls_migrated"] += 1

            # 6. core_profiles & legacy meta core_snapshot -> Table 7 (runtime_state)
            if _table_exists(src, "core_profiles"):
                for row in src.execute("SELECT * FROM core_profiles").fetchall():
                    r = dict(row)
                    target.set_core_snapshot(
                        r.get("profile_text") or "",
                        _decode_json(r.get("procedural_rules"), []),
                        user_id=r["user_id"],
                        agent_id=r["agent_id"],
                        updated_at=float(r.get("updated_at") or time.time()),
                    )
                    counts["core_profiles_migrated"] += 1
            if _table_exists(src, "meta"):
                for row in src.execute("SELECT key, value FROM meta WHERE key LIKE 'core_snapshot:%'").fetchall():
                    k = str(row["key"])
                    pair = _decode_json(k.split(":", 1)[1], ["default", "default"])
                    uid = str(pair[0]) if isinstance(pair, list) and pair else "default"
                    aid = str(pair[1]) if isinstance(pair, list) and len(pair) > 1 else "default"
                    snap = _decode_json(row["value"], {})
                    if isinstance(snap, dict):
                        target.set_core_snapshot(
                            str(snap.get("core_profile") or ""),
                            list(snap.get("procedural_rules") or ()),
                            user_id=uid,
                            agent_id=aid,
                        )
                        counts["core_profiles_migrated"] += 1

            # 7. legacy observations table -> Table 2 (memory_rules kind='belief', memory_type='observation', idempotent!)
            if _table_exists(src, "observations"):
                for row in src.execute("SELECT * FROM observations ORDER BY created_at ASC, id ASC").fetchall():
                    r = dict(row)
                    oid = str(r["id"])
                    if r.get("status") == "deleted":
                        continue
                    uid = str(r.get("user_id") or "default")
                    aid = str(r.get("agent_id") or "default")
                    content = str(r.get("content") or "").strip()
                    if not content:
                        continue
                    dids = [fact_id_map.get(str(d), str(d)) for d in _decode_json(r.get("derived_from_fact_ids"), [])]
                    stids = [turn_id_map.get(int(t), int(t)) for t in _decode_json(r.get("source_turn_ids"), []) if str(t).isdigit()]
                    ts = float(r.get("created_at") or time.time())
                    with target.transaction():
                        target.insert_rule(
                            rule_id=oid,
                            plain=content,
                            title=f"Observation: {content[:48]}",
                            kind="belief",
                            memory_type="observation",
                            epistemic_scope="observation",
                            user_id=uid,
                            agent_id=aid,
                            session_id="default",
                            scope_key=f"user:{uid}",
                            confidence=float(r.get("confidence") if r.get("confidence") is not None else 0.85),
                            ingest_time=ts,
                            event_time_start=ts,
                            source_turn_ids=stids,
                            derived_from_ids=dids,
                        )
                    counts["facts_migrated"] += 1

            health = target.health_check()
            return {
                "ok": True,
                "source_db": str(src_path),
                "target_db": str(target_db),
                "target_schema": health["schema"],
                "target_tables": health["tables"],
                **counts,
            }
    finally:
        src.close()
