"""Dual-track ingestion: Raw-First Conversational Track (0 LLM, <1ms) + salience-gated Procedural Rule Track."""
from __future__ import annotations

import json
import re
import time

from agentmem_core.chrono import parse_session_clock
from agentmem_core.core.episodes import EpisodeLog, build_turn_index_with_span
from agentmem_core.core.facts import UnifiedFactLedger
from agentmem_core.core.scopes import normalize_override_key, normalize_scope_key
from agentmem_core.core.supersede import (
    SlotSupersedeTracker,
    extract_state_slot,
    reconcile_slot_chain,
    resolve_relative_occurrence_span,
)
from agentmem_core.redact import redact_secrets as _redact_secrets
from agentmem_core.foresight import interval
from agentmem_core.identifiers import extract_identifiers
from agentmem_core.lifecycle import (
    allergy_slot,
    changes_state,
    content_hash,
    explicit_preference,
    is_constraint,
    is_taboo,
)
from agentmem_core.linguistics import entity_name
from agentmem_core.textutil import normalize_entity, strip_step_tags
from agentmem_core.versioning import extract_versions, version_key
from agentmem_core.vfs.models import (
    enforce_rule_state_machine,
    evaluate_salience_gate,
    format_structured_rule,
    make_index_summary,
    normalize_node_path,
)

_GENERIC_SPEAKERS = frozenset({"user", "assistant", "system", "agent", "tool", ""})
_PROPER_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,2})\b")
_CJK_PROPER_STOP = frozenset({"I", "The", "This", "That", "These", "Those", "Yes", "No", "Well", "Hey", "Hi", "Hello", "Thanks", "Thank", "Sure", "Okay", "Ok", "Actually", "Just", "Really", "Also", "Yesterday", "Today", "Tomorrow", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"})
_PREFERENCE_SLOT_RE = re.compile(
    r"^(?:[^:]{1,128}:\s*)?I (?:now |currently )?prefer [^.!?;\n]+? for "
    r"(?:my |the )?([a-z]+(?: [a-z]+){0,2})(?=\s*[.!?;]|$)",
    re.I,
)


def _extract_deterministic_entity_keys(text: str, speaker: str | None) -> list[tuple[str, str]]:
    """Extract deterministic entity keys (speaker + named proper phrases) in microseconds."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    if speaker and speaker.strip().casefold() not in _GENERIC_SPEAKERS:
        cname = entity_name(speaker)
        if cname:
            norm = f"entity:{normalize_entity(cname)}"
            seen.add(norm)
            out.append((speaker.strip(), norm))
            parts = cname.split()
            if len(parts) >= 2:
                for p in (parts[0], parts[-1]):
                    pn = f"entity:{normalize_entity(p)}"
                    if pn not in seen:
                        seen.add(pn)
                        out.append((p, pn))
    for m in _PROPER_ENTITY_RE.finditer(text):
        phrase = m.group(1).strip()
        if len(phrase) < 2 or phrase in _CJK_PROPER_STOP:
            continue
        first = phrase.split()[0]
        if first in _CJK_PROPER_STOP and len(phrase.split()) == 1:
            continue
        norm = f"entity:{normalize_entity(phrase)}"
        if norm not in seen:
            seen.add(norm)
            out.append((phrase, norm))
        if len(out) >= 12:
            break
    return out


def _extract_turn_slot(clean: str, speaker: str | None) -> tuple[str | None, str | None]:
    """Extract canonical lightweight supersede slot for a conversational turn."""
    slot = extract_state_slot(clean, speaker=speaker)
    if slot is not None:
        return slot.slot_key, slot.slot_value
    aslot = allergy_slot(clean, speaker)
    if aslot:
        subj = (speaker or "user").strip().casefold()
        return f"{subj}:{aslot}", clean[:120].casefold()
    if m := _PREFERENCE_SLOT_RE.match(clean):
        subj = (speaker or "user").strip().casefold()
        target = " ".join(m.group(1).casefold().split())
        return f"{subj}:preference:{target}", clean[:120].casefold()
    return None, None


def ingest_conversational_turn(
    engine,
    episodes: EpisodeLog,
    ledger: UnifiedFactLedger,
    text: str,
    *,
    supersede: SlotSupersedeTracker | None = None,
    user_id: str = "default",
    agent_id: str = "default",
    session_id: str = "default",
    scope_key: str | None = None,
    override_key: str = "",
    role: str = "user",
    timestamp: float | None = None,
    event_time: float | None = None,
    mention_time: float | str | None = None,
    speaker: str | None = None,
    idempotency_key: str | None = None,
    ttl_seconds: float | None = None,
    expires_at: float | str | None = None,
    valid_from: float | str | None = None,
    metadata: dict | None = None,
    redact_secrets: bool | None = None,
    precomputed_vector=None,
) -> dict:
    """Raw-First conversational ingest track: 0 LLM, <1ms, zero rewriting, O(1) exact dedup."""
    mention = parse_session_clock(mention_time)
    now = float(timestamp) if timestamp is not None else (mention if mention is not None else engine._now())
    eff_mention = now if mention is None else mention
    eff_event = float(event_time) if event_time is not None else now
    eff_speaker = speaker or role
    raw_text = text or ""
    do_redact = bool(getattr(engine, "redact_secrets", True)) if redact_secrets is None else bool(redact_secrets)
    redacted_kinds: list[str] = []
    if do_redact and raw_text:
        raw_text, redacted_kinds = _redact_secrets(raw_text)
    clean = strip_step_tags(raw_text).strip()
    chash = content_hash(clean) if clean else ""
    eff_scope = normalize_scope_key(scope_key or (f"user:{user_id}" if user_id else "global"))
    eff_override = normalize_override_key(override_key)

    # 1. O(1) exact idempotency_key check (zero vector search!)
    if idempotency_key:
        existing_row = engine.store.conn.execute(
            """SELECT turn_id FROM raw_turns
               WHERE user_id=? AND agent_id=? AND idempotency_key=? AND status != 'deleted'
               LIMIT 1""",
            (user_id, agent_id, idempotency_key),
        ).fetchone()
        if existing_row is not None:
            tid = int(existing_row["turn_id"])
            return {
                "deduplicated": True,
                "dedup_level": "idempotency_key",
                "turn_id": tid,
                "transcript_id": f"tr_turn_{tid}",
                "facts": [],
                "operations": [],
                "superseded_fact_ids": [],
                "track": "conversational",
                "raw_first": True,
            }

    # 2. O(1) exact (user_id, agent_id, session_id, role, content_hash) dedup (zero vector search!)
    valid_from_ts, expires_at_ts = interval(
        clean if role == "user" else "",
        now,
        ttl_seconds=ttl_seconds,
        expires_at=expires_at,
        valid_from=valid_from,
    )
    if chash and len(clean) >= 16 and expires_at_ts is None and not idempotency_key and not changes_state(clean):
        dup_row = engine.store.conn.execute(
            """SELECT turn_id, event_ts FROM raw_turns
               WHERE user_id=? AND agent_id=? AND session_id=? AND role=?
                 AND content_hash=? AND status='active'
               ORDER BY turn_id DESC LIMIT 1""",
            (user_id, agent_id, session_id, role, chash),
        ).fetchone()
        if dup_row is not None and abs(eff_event - float(dup_row["event_ts"])) <= 300.0:
            tid = int(dup_row["turn_id"])
            return {
                "deduplicated": True,
                "dedup_level": "content_hash",
                "turn_id": tid,
                "transcript_id": f"tr_turn_{tid}",
                "facts": [],
                "operations": [],
                "superseded_fact_ids": [],
                "track": "conversational",
                "raw_first": True,
            }

    # 3. Deterministic Raw-First indexing metadata (pure regex/stemmer, 0 LLM, verbatim text preserved!)
    indexed_text, occ_ts, occ_end_ts = build_turn_index_with_span(raw_text, speaker=eff_speaker, mention_time=eff_mention)
    rel_span = resolve_relative_occurrence_span(clean, eff_mention) if clean else None
    if rel_span is not None and rel_span.start is not None:
        # Prefer explicit relative anchor (e.g. "today" / "last week" / "上个月") with exact calendar bounds
        occ_ts = float(rel_span.start)
        occ_end_ts = float(rel_span.end) if rel_span.end is not None else occ_ts
    elif occ_end_ts is None:
        occ_end_ts = occ_ts

    taboo_flag = 1 if (role == "user" and clean and is_taboo(clean)) else 0
    constraint_flag = 1 if (role == "user" and clean and is_constraint(clean)) else 0
    pref_obj = explicit_preference(clean, eff_speaker) if (role == "user" and clean) else None
    pref_json = json.dumps(pref_obj, ensure_ascii=False) if pref_obj is not None else None
    meta_payload = dict(metadata) if metadata else {}
    if redacted_kinds:
        meta_payload["secrets_redacted"] = redacted_kinds
    meta_json = json.dumps(meta_payload, ensure_ascii=False) if meta_payload else "{}"

    slot_key, slot_val = (None, None)
    if supersede is not None and role == "user" and clean:
        slot_key, slot_val = _extract_turn_slot(clean, eff_speaker)

    # 4. Single-transaction atomic write: raw_turns + raw_turns_fts + turn_vectors + exact_identifiers + scoped slot supersede
    superseded_ids: list[str] = []
    current_superseded_by: int | None = None
    historical_backfill = False
    with engine.store.transaction():
        turn_id = engine.store.append_raw_turn(
            raw_text,
            now,
            event_ts=eff_event,
            ingest_ts=now,
            scope=(user_id, agent_id, session_id),
            role=role,
            speaker=eff_speaker,
            mention_time=eff_mention,
            scope_key=eff_scope,
            override_key=eff_override,
            valid_from=valid_from_ts,
            expires_at=expires_at_ts,
            occurrence_start=occ_ts,
            occurrence_end=occ_end_ts,
            slot_key=slot_key,
            slot_value=slot_val,
            content_hash_val=chash,
            idempotency_key=idempotency_key,
            is_taboo_flag=taboo_flag,
            is_constraint_flag=constraint_flag,
            preference_json=pref_json,
            metadata_json=meta_json,
            fts_source=indexed_text or clean,
        )

        # Scoped full-timeline slot supersede reconciliation (handles both forward updates & out-of-order backfills)
        if slot_key and slot_val is not None:
            reconciled = reconcile_slot_chain(
                engine.store.conn,
                user_id=user_id,
                agent_id=agent_id,
                scope_key=eff_scope,
                slot_key=slot_key,
                current_turn_id=turn_id,
            )
            superseded_ids = [f"turn:{old_tid}" for old_tid in reconciled["superseded_turn_ids"]]
            current_superseded_by = reconciled["current_superseded_by"]
            historical_backfill = bool(reconciled["historical_backfill"])
            # Mark any beliefs derived from superseded source turns as stale automatically
            if superseded_ids:
                old_tids = [int(s.split(":", 1)[1]) for s in superseded_ids]
                derived_map = engine.store.facts_for_turn_ids(old_tids, user_id=user_id, agent_id=agent_id, include_superseded=False)
                stale_rule_ids = sorted({rid for rids in derived_map.values() for rid in rids})
                for rid in stale_rule_ids:
                    engine.store.conn.execute(
                        """UPDATE memory_rules
                           SET staleness_status='stale', stale_reason='source_turn_superseded',
                               stale_detected_at=?, is_stale=1, updated_at=?
                           WHERE id=? AND kind='belief' AND user_id=? AND agent_id=?""",
                        (now, now, rid, user_id, agent_id),
                    )

        # Deterministic exact_identifiers + 8-type versions + lightweight entity keys (0 LLM!)
        mem_id = f"turn:{turn_id}"
        ident_rows: list[tuple[str, str, str, str]] = []
        if clean:
            for item in extract_identifiers(clean):
                ident_rows.append((mem_id, item.ident, item.ident_norm, item.ident_type))
            for ver in extract_versions(clean):
                for depth in range(1, ver.precision_depth + 1):
                    ident_rows.append((mem_id, ver.literal, version_key(ver.numeric_tuple[:depth]), "version_precision"))
                if ver.qualifier_op != "==":
                    ident_rows.append((mem_id, ver.literal, "version-range:" + ver.product_family, "version_precision"))
            for raw_ent, ent_norm in _extract_deterministic_entity_keys(clean, eff_speaker):
                ident_rows.append((mem_id, raw_ent, ent_norm, "entity_key"))
        if ident_rows:
            engine.store.conn.executemany(
                "INSERT OR IGNORE INTO exact_identifiers(memory_id, ident, ident_norm, ident_type) VALUES (?,?,?,?)",
                ident_rows,
            )

        # Index turn vector inside the same transaction (zero extra disk sync!)
        episodes.index_turn_vector(
            turn_id,
            raw_text,
            embedder=getattr(engine.store, "embedder", None),
            vector=precomputed_vector,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            scope_key=eff_scope,
            speaker=eff_speaker,
            mention_time=eff_mention,
            indexed_text=indexed_text or clean,
            occurrence_start=occ_ts,
        )

    return {
        "deduplicated": False,
        "turn_id": turn_id,
        "transcript_id": f"tr_turn_{turn_id}",
        "facts": [],
        "operations": [{"action": "RAW_INSERT", "line_id": f"turn:{turn_id}", "turn_id": turn_id}],
        "superseded_fact_ids": superseded_ids,
        "superseded_by": f"turn:{current_superseded_by}" if current_superseded_by is not None else None,
        "historical_backfill": historical_backfill,
        "scope_key": eff_scope,
        "occurrence_start": occ_ts,
        "occurrence_end": occ_end_ts,
        "track": "conversational",
        "raw_first": True,
        **({"secrets_redacted": redacted_kinds} if redacted_kinds else {}),
    }


def ingest_procedural_rule(
    engine,
    episodes: EpisodeLog,
    ledger: UnifiedFactLedger,
    path: str,
    *,
    title: str,
    trigger_condition: str,
    action: str,
    verification_result: str = "",
    notes: str = "",
    index_summary: str = "",
    user_id: str = "default",
    agent_id: str = "default",
    session_id: str = "default",
    scope_key: str | None = None,
    override_key: str = "",
    confidence_score: float = 0.85,
    verification_status: str = "verified",
    salience_tag: str = "core_rule",
    always_active: bool = False,
    visible_in_context: bool = False,
    reusable_pattern: bool = True,
    future_pitfall_risk: bool = True,
    source_turn_ids: list[int] | tuple[int, ...] = (),
    source_transcript_ids: list[str] | tuple[str, ...] = (),
    expected_version: int | None = None,
    batch_id: str | None = None,
    timestamp: float | None = None,
    redact_secrets: bool | None = None,
) -> dict:
    """Procedural rule track: 3-question salience gate + state machine + optimistic lock -> unified kind='rule'."""
    do_redact = bool(getattr(engine, "redact_secrets", True)) if redact_secrets is None else bool(redact_secrets)
    if do_redact:
        title = _redact_secrets(title)[0]
        trigger_condition = _redact_secrets(trigger_condition)[0]
        action = _redact_secrets(action)[0]
        verification_result = _redact_secrets(verification_result)[0]
        notes = _redact_secrets(notes)[0]
        index_summary = _redact_secrets(index_summary)[0]
    accepted, reason = evaluate_salience_gate(
        visible_in_context=visible_in_context,
        reusable_pattern=reusable_pattern,
        future_pitfall_risk=future_pitfall_risk,
    )
    gate = {"accepted": accepted, "reason": reason}
    if not accepted:
        return {
            "accepted": False,
            "gate": gate,
            "fact_id": None,
            "path": normalize_node_path(path)[1],
            "track": "procedural_rule",
        }

    _, norm_path = normalize_node_path(path)
    now = time.time() if timestamp is None else float(timestamp)
    structured = format_structured_rule(
        title=title,
        trigger_condition=trigger_condition,
        action=action,
        verification_result=verification_result,
        notes=notes,
    )
    verification_status, confidence_score = enforce_rule_state_machine(
        verification_status=verification_status,
        confidence_score=confidence_score,
        verification_result=verification_result,
    )

    # Check optimistic lock BEFORE writing so a lock conflict leaves the ledger untouched
    eff_scope = scope_key or (f"user:{user_id}" if user_id else "global")
    existing = ledger.get_active_by_path(norm_path, user_id=user_id, agent_id=agent_id, scope_key=eff_scope)
    if expected_version is not None:
        from agentmem_core.vfs.models import OptimisticLockError

        actual_version = int(existing["version"]) if existing else 0
        if actual_version != expected_version:
            raise OptimisticLockError(norm_path, expected_version, actual_version)

    # Atomic single-transaction write into raw_turns (provenance) + memory_rules + memory_fts + memory_vectors + exact_identifiers
    summary = make_index_summary(title, structured, index_summary)
    with engine.store.transaction():
        turns = list(source_turn_ids)
        tids = list(source_transcript_ids)
        if not turns:
            raw_text = f"[rule:{norm_path}] {title}: {structured}"
            turn_id = engine.store.append_raw_turn(
                raw_text,
                now,
                event_ts=now,
                ingest_ts=now,
                scope=(user_id, agent_id, session_id),
                role="system",
                speaker="system",
                mention_time=now,
                scope_key=normalize_scope_key(eff_scope),
                override_key="",
                metadata_json=json.dumps({"vfs_path": norm_path, "kind": "rule"}, ensure_ascii=False),
                fts_source=raw_text,
            )
            turns = [turn_id]
            tr_ref = f"tr_turn_{turn_id}"
            if tr_ref not in tids:
                tids.append(tr_ref)

        rule_row = engine.store.insert_rule(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            kind="rule",
            memory_type="procedural",
            epistemic_scope="procedural",
            scope_key=normalize_scope_key(eff_scope),
            override_key=normalize_override_key(override_key),
            vfs_path=None,
            parent_path=None,
            title=title.strip(),
            plain=structured,
            index_summary=summary,
            trigger_text=trigger_condition.strip(),
            confidence=float(confidence_score),
            verification_status=verification_status,
            salience_tag=salience_tag,
            always_active=always_active,
            source_turn_ids=turns,
            source_transcript_ids=tids,
            timestamp=now,
            is_constraint=bool(always_active or salience_tag == "taboo"),
        )
        fact_id = rule_row["id"]
        meta = ledger.attach(
            fact_id=fact_id,
            user_id=user_id,
            agent_id=agent_id,
            kind="rule",
            scope_key=eff_scope,
            override_key=override_key,
            vfs_path=norm_path,
            title=title.strip(),
            content=structured,
            index_summary=summary,
            verification_status=verification_status,
            salience_tag=salience_tag,
            always_active=always_active,
            source_transcript_ids=tids,
            expected_version=expected_version,
            batch_id=batch_id,
            timestamp=now,
        )
    return {
        "accepted": True,
        "gate": gate,
        "fact_id": fact_id,
        "path": norm_path,
        "version": meta["version"],
        "index_summary": meta["index_summary"],
        "meta": meta,
        "track": "procedural_rule",
    }
