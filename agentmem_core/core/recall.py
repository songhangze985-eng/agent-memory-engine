"""Raw-First unified recall: raw_turns hybrid RRF + exact/version precision + structured rules/beliefs + M2/M3 moats."""
from __future__ import annotations

import json
import math
import re
import time

from agentmem_core.assembler import compact_evidence as _compact_evidence, fit_context as _fit_context
from agentmem_core.core.episodes import EpisodeLog
from agentmem_core.core.facts import UnifiedFactLedger
from agentmem_core.core.graph_enum import coverage_first_session_pack, enumerate_entity_graph_candidates
from agentmem_core.core.plan import QueryPlan, RecallConfig, build_query_plan, plan_with_llm_if_needed
from agentmem_core.core.scopes import ScopeChain, apply_scope_precedence, normalize_scope_key
from agentmem_core.core.supersede import SlotSupersedeTracker, resolve_relative_occurrence, resolve_relative_occurrence_span
from agentmem_core.core.text import stem_terms
from agentmem_core.extract import is_greeting
from agentmem_core.identifiers import compares_versions
from agentmem_core.router import CASUAL, route_query
from agentmem_core.storage.base import RecallFilter
from agentmem_core.textutil import strip_step_tags
from agentmem_core.versioning import extract_versions, score_version_match, version_key


_TABOO_QUERY_RE = re.compile(
    r"过敏|忌口|禁忌|例外|注意|限制|特别情况|饮食|不能吃|禁止|"
    r"\b(?:allerg\w*|taboo|exception|restriction|special\s+case|dietary|avoid|forbidden|constraint|cannot\s+eat)\b",
    re.I,
)


def _recency_weight(ts: float | None, reference_time: float | None, half_life_days: float = 90.0) -> float:
    if ts is None or reference_time is None:
        return 0.5
    age_days = max(0.0, (float(reference_time) - float(ts)) / 86400.0)
    return math.exp(-math.log(2.0) * age_days / max(1.0, half_life_days))


def _is_pinned(fact: dict) -> bool:
    return bool(
        fact.get("exact_ident_hit")
        or fact.get("version_confidence", 0) > 0
        or fact.get("temporary_priority")
        or fact.get("attention_weight", 1.0) > 1.0
    )


def _fact_effective_span(fact: dict) -> tuple[float, float]:
    occ_start = fact.get("occurrence_start")
    occ_end = fact.get("occurrence_end")
    if occ_start is not None:
        s = float(occ_start)
        e = float(occ_end) if occ_end is not None else s
        return (s, max(s, e))
    mention = fact.get("mention_time")
    rel_span = resolve_relative_occurrence_span(fact.get("plain") or fact.get("text") or "", mention)
    if rel_span is not None and rel_span.start is not None:
        s = float(rel_span.start)
        e = float(rel_span.end) if rel_span.end is not None else s
        return (s, max(s, e))
    if mention is not None:
        m = float(mention)
        return (m, m)
    fallback = float(fact.get("event_time_start") or fact.get("ingest_time") or 0.0)
    return (fallback, fallback)


def _fact_effective_ts(fact: dict) -> float:
    return _fact_effective_span(fact)[0]


def _fact_validity_start(fact: dict) -> float:
    if fact.get("valid_from") is not None:
        return float(fact["valid_from"])
    if fact.get("occurrence_start") is not None:
        return float(fact["occurrence_start"])
    return _fact_mention_ts(fact)


def _fact_mention_ts(fact: dict) -> float:
    for key in ("mention_time", "event_time_start", "ingest_time"):
        val = fact.get(key)
        if val is not None:
            return float(val)
    return 0.0


_UPDATE_TURN_CUE = re.compile(
    r"\b(?:now|currently|switched|upgraded|changed|updated|moved\s+to|so\s+far|just\s+realized|"
    r"just\s+finished|actually\s+watched|limit|increased|decreased|instead|replaced|lost\s+\d+)\b|"
    r"现在|目前|改成|换成|升级|最新",
    re.I,
)
_MULTI_AGG_GUARD = re.compile(r"\b(?:all|both|every|list|altogether|combined|in\s+total)\b|全部|所有|列出|一共", re.I)


_SENT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_NUM_TOK_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
    re.I,
)
_COUNT_OR_STATE_Q = re.compile(
    r"\b(?:how\s+many|how\s+much|how\s+long|currently|now|latest|most\s+recent|new\s+|did\s+i\s+finish|what\s+is\s+my)\b|目前|现在|最新|多少",
    re.I,
)


def _best_query_sentence(text: str, q_content: set[str]) -> tuple[str, set[str], set[str]]:
    """Extract the highest query-matching sentence window (plus following declarative sentence if rhetorical ?)."""
    cleaned = strip_step_tags(text or "")
    sents = [s.strip() for s in _SENT_RE.split(cleaned) if s.strip()] or [cleaned]
    best_idx = 0
    best_hits = -1
    for idx, sent in enumerate(sents):
        hits = len(q_content & stem_terms(sent))
        if hits > best_hits:
            best_hits = hits
            best_idx = idx
    snippet = sents[best_idx]
    if snippet.rstrip().endswith(("?", "？")) and best_idx + 1 < len(sents):
        snippet = snippet + " " + sents[best_idx + 1]
    stems = stem_terms(snippet)
    nums = {m.group(1).casefold() for m in _NUM_TOK_RE.finditer(snippet)}
    return snippet, stems, nums


def _resolve_cross_session_updates(ranked: list[dict], query: str, qplan: QueryPlan) -> list[dict]:
    """Promote chronologically newer state updates ONLY when strong query-focused update evidence exists.

    Strictly disabled on historical, temporal, and multi-item aggregation queries so
    LoCoMo temporal/multi-hop and LongMemEval multi-session queries are never degraded.
    """
    if qplan.is_historical or qplan.is_temporal or qplan.change_direction_ask or _MULTI_AGG_GUARD.search(query or ""):
        return ranked
    if len(ranked) < 2:
        return ranked

    q_stems = stem_terms(query)
    if not q_stems:
        return ranked

    top_slice = [dict(f) for f in ranked[:12]]
    tail = ranked[12:]
    known_speakers = {str(f.get("speaker") or "").casefold() for f in top_slice if f.get("speaker")}
    q_content = {s for s in q_stems if s not in known_speakers} or q_stems
    focused = [_best_query_sentence(f.get("plain") or f.get("text") or "", q_content) for f in top_slice]
    state_like_q = bool(_COUNT_OR_STATE_Q.search(query or ""))

    older_indices: set[int] = set()
    latest_indices: set[int] = set()
    for i in range(len(top_slice)):
        fi = top_slice[i]
        if _is_pinned(fi) or fi.get("role", "user") != "user" or not fi.get("session_id"):
            continue
        snip_i, stems_i, nums_i = focused[i]
        if len(q_content & stems_i) < 2:
            continue
        for j in range(i + 1, len(top_slice)):
            fj = top_slice[j]
            if _is_pinned(fj) or fj.get("role", "user") != "user" or not fj.get("session_id"):
                continue
            if fj["session_id"] == fi["session_id"]:
                continue
            if normalize_scope_key(fj.get("scope_key")) != normalize_scope_key(fi.get("scope_key")):
                continue
            snip_j, stems_j, nums_j = focused[j]
            if len(q_content & stems_j) < 2:
                continue
            non_num_i = {t for t in stems_i if not t.isdigit() and t not in known_speakers}
            non_num_j = {t for t in stems_j if not t.isdigit() and t not in known_speakers}
            shared_q = (q_content & non_num_i) & non_num_j
            if len(shared_q) < 2:
                continue
            sent_jac = len(non_num_i & non_num_j) / max(1, len(non_num_i | non_num_j))
            same_attr = bool(fi.get("attribute") and fi.get("attribute") == fj.get("attribute"))
            ti, tj = _fact_mention_ts(fi), _fact_mention_ts(fj)
            if abs(ti - tj) < 3600.0:
                continue
            newer_idx, older_idx = (j, i) if tj > ti else (i, j)
            newer_snip = focused[newer_idx][0]
            diff_nums = bool(nums_i and nums_j and nums_i != nums_j)
            has_cue = bool(_UPDATE_TURN_CUE.search(newer_snip))
            # Fire when BOTH query-focused sentences express competing values for the same user predicate:
            # 1) Same attribute or slot_key, OR
            # 2) State/count question + differing numeric values + shared >=2 query content stems, OR
            # 3) Explicit update query + update cue in newer session + shared >=2 query stems, OR
            # 4) High sentence-level template overlap (>=0.28) + update cue or differing numbers
            same_slot = bool(fi.get("slot_key") and fi.get("slot_key") == fj.get("slot_key"))
            if not (
                same_attr
                or same_slot
                or (state_like_q and diff_nums and sent_jac >= 0.16)
                or (qplan.is_update_query and has_cue and sent_jac >= 0.16)
                or (sent_jac >= 0.28 and (has_cue or diff_nums))
            ):
                continue
            older_indices.add(older_idx)
            latest_indices.add(newer_idx)

    if not older_indices:
        return ranked

    strict_latest = latest_indices - older_indices
    for idx in strict_latest:
        top_slice[idx]["temporal_role"] = "latest"
        top_slice[idx]["is_update_latest"] = True
    for idx in older_indices:
        top_slice[idx]["temporal_role"] = "older"
        top_slice[idx]["state_tag"] = "[历史已变更]"

    # Swap competing latest directly into the older fact's higher rank slot
    reordered = list(top_slice)
    for old_idx in sorted(older_indices):
        for new_idx in sorted(strict_latest):
            pos_old = next((k for k, f in enumerate(reordered) if f["id"] == top_slice[old_idx]["id"]), None)
            pos_new = next((k for k, f in enumerate(reordered) if f["id"] == top_slice[new_idx]["id"]), None)
            if pos_old is not None and pos_new is not None and pos_old < pos_new:
                item_new = reordered.pop(pos_new)
                reordered.insert(pos_old, item_new)
    return [*reordered, *tail]


def _make_raw_turn_candidate(
    hit: dict,
    *,
    user_id: str,
    agent_id: str,
    query: str,
    packing_mode: str,
) -> dict:
    """Materialize a verbatim ``raw_turns`` hit as a first-class candidate in ``ranked``."""
    tid = int(hit["turn_id"])
    raw_text = strip_step_tags(hit.get("text") or "").strip()
    event_ts = float(hit.get("event_ts") or 0.0)
    ingest_ts = float(hit.get("ingest_ts") or event_ts)
    mention_ts = float(hit["mention_time"]) if hit.get("mention_time") is not None else event_ts
    role = str(hit.get("role") or "user")
    speaker = hit.get("speaker") or role
    rel_span = resolve_relative_occurrence_span(raw_text, mention_ts) if hit.get("occurrence_start") is None else None
    occ = float(hit["occurrence_start"]) if hit.get("occurrence_start") is not None else (
        float(rel_span.start) if (rel_span is not None and rel_span.start is not None) else None
    )
    occ_end = float(hit["occurrence_end"]) if hit.get("occurrence_end") is not None else (
        float(rel_span.end) if (rel_span is not None and rel_span.end is not None) else occ
    )
    epistemic = "experience" if role in {"assistant", "tool"} else "world"
    pref_raw = hit.get("preference_json")
    pref_obj = None
    if pref_raw:
        if isinstance(pref_raw, dict):
            pref_obj = pref_raw
        else:
            try:
                pref_obj = json.loads(pref_raw)
            except Exception:
                pref_obj = None
    status = str(hit.get("status") or "active")
    is_taboo_flag = bool(hit.get("is_taboo"))
    is_constraint_flag = bool(hit.get("is_constraint"))
    kind = "preference" if pref_obj is not None else ("experience" if epistemic == "experience" else "world")
    cand = {
        "id": f"turn:{tid}",
        "turn_id": tid,
        "is_raw_turn": True,
        "kind": kind,
        "memory_type": "raw_turn",
        "epistemic_scope": epistemic,
        "user_id": user_id,
        "agent_id": agent_id,
        "session_id": str(hit.get("session_id") or "default"),
        "scope_key": str(hit.get("scope_key") or (f"user:{user_id}" if user_id else "global")),
        "override_key": str(hit.get("override_key") or ""),
        "role": role,
        "speaker": speaker,
        "plain": raw_text,
        "text": raw_text,
        "status": status,
        "valid_from": hit.get("valid_from"),
        "valid_until": hit.get("valid_until"),
        "expires_at": hit.get("expires_at"),
        "is_stale": 0,
        "is_taboo": is_taboo_flag,
        "is_constraint": is_constraint_flag,
        "explicit_preference": pref_obj,
        "slot_key": hit.get("slot_key"),
        "slot_value": hit.get("slot_value"),
        "superseded_by": hit.get("superseded_by"),
        "event_time_start": event_ts,
        "event_time": event_ts,
        "ingest_time": ingest_ts,
        "mention_time": mention_ts,
        "occurrence_start": occ,
        "occurrence_end": occ_end,
        "confidence": 1.0,
        "revision": 0,
        "source_turn_ids": [tid],
        "source_step_ids": [],
        "derived_from_ids": [],
        "tool_call_ids": [],
        "zkeys": [],
        "entity_z_keys": [],
        "category_z_keys": [],
        "ce_score": 0.35,
        "final_score": float(hit.get("turn_rrf_score") or 0.0),
        "rrf_norm": float(hit.get("turn_rrf_score") or 0.0),
        "turn_rrf_score": float(hit.get("turn_rrf_score") or 0.0),
        "exact_hit_ratio": 0.0,
        "exact_ident_hit": False,
        "version_mismatch": False,
        "episode_fts_hit": True,
        "zone": "INNER",
    }
    if packing_mode == "token_budget":
        cand = _compact_evidence(query, cand)
    return cand


def _search_raw_turns_exact_and_versions(
    store,
    qplan: QueryPlan,
    *,
    user_id: str,
    agent_id: str,
    session_id: str | None,
    as_of: float | None,
    packing_mode: str,
    top_n: int = 24,
) -> tuple[list[dict], str | None]:
    """Precision-gated exact identifier & 8-type version retrieval directly over ``raw_turns``."""
    include_sup = not qplan.exclude_superseded
    candidates_by_tid: dict[int, dict] = {}
    empty_reason: str | None = None

    if qplan.versions:
        ver_keys: set[str] = set()
        for v in qplan.versions:
            ver_keys.add(version_key(v.numeric_tuple[: min(2, v.precision_depth)]))
            if v.qualifier_op != "==":
                ver_keys.add(version_key(v.numeric_tuple[:1]))
            ver_keys.add("version-range:" + v.product_family)
        raw_hits = store.search_turn_identifiers(
            ver_keys,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_sup,
            ident_types=("version_precision",),
            top_n=top_n * 2,
        )
        is_compare = compares_versions(qplan.query)
        for row in raw_hits:
            if as_of is not None:
                if row.get("valid_from") is not None and float(row["valid_from"]) > float(as_of):
                    continue
                if row.get("expires_at") is not None and float(row["expires_at"]) <= float(as_of):
                    continue
            clean = strip_step_tags(row.get("text") or "")
            f_vers = extract_versions(clean)
            if not f_vers:
                continue
            best_conf = 0.0
            best_grade = ""
            best_pre = False
            conflict = False
            for qv in qplan.versions:
                q_best = 0.0
                for fv in f_vers:
                    m = score_version_match(qv, fv)
                    if m.confidence > q_best:
                        q_best = float(m.confidence)
                        best_grade = m.match_type
                        best_pre = bool(fv.prerelease)
                if q_best <= 0.0:
                    conflict = True
                best_conf = max(best_conf, q_best)
            if not is_compare and not qplan.is_historical and (conflict or best_conf <= 0.0):
                continue
            cand = _make_raw_turn_candidate(
                row,
                user_id=user_id,
                agent_id=agent_id,
                query=qplan.query,
                packing_mode=packing_mode,
            )
            cand["version_confidence"] = best_conf
            cand["version_grade"] = best_grade
            cand["version_prerelease"] = best_pre
            cand["exact_ident_hit"] = best_conf > 0.0
            cand["exact_hit_ratio"] = 1.0 if best_conf > 0.0 else 0.0
            cand["ce_score"] = max(0.55, best_conf)
            cand["final_score"] = max(0.55, best_conf)
            candidates_by_tid[int(row["turn_id"])] = cand
        if not candidates_by_tid and not qplan.is_historical and not is_compare:
            empty_reason = "no_exact_version"

    non_ver_idents = [item for item in qplan.identifiers if item.ident_type != "version"]
    if non_ver_idents and empty_reason is None:
        ident_norms = [item.ident_norm for item in non_ver_idents]
        raw_hits = store.search_turn_identifiers(
            ident_norms,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_sup,
            top_n=top_n,
        )
        for row in raw_hits:
            if as_of is not None:
                if row.get("valid_from") is not None and float(row["valid_from"]) > float(as_of):
                    continue
                if row.get("expires_at") is not None and float(row["expires_at"]) <= float(as_of):
                    continue
            tid = int(row["turn_id"])
            ratio = min(1.0, float(row.get("exact_ident_hit", 1)) / max(1, len(non_ver_idents)))
            if tid in candidates_by_tid:
                candidates_by_tid[tid]["exact_ident_hit"] = True
                candidates_by_tid[tid]["exact_hit_ratio"] = max(candidates_by_tid[tid]["exact_hit_ratio"], ratio)
                candidates_by_tid[tid]["final_score"] += 0.35 * ratio
            else:
                cand = _make_raw_turn_candidate(
                    row,
                    user_id=user_id,
                    agent_id=agent_id,
                    query=qplan.query,
                    packing_mode=packing_mode,
                )
                cand["exact_ident_hit"] = True
                cand["exact_hit_ratio"] = ratio
                cand["ce_score"] = 0.75 + 0.20 * ratio
                cand["final_score"] = 0.75 + 0.35 * ratio
                candidates_by_tid[tid] = cand
        if not candidates_by_tid:
            empty_reason = "no_exact_identifier"

    ordered = sorted(
        candidates_by_tid.values(),
        key=lambda f: (
            -float(f.get("version_confidence", 0.0)),
            bool(f.get("version_prerelease")) if f.get("version_grade") == "CONTAINED_SPECIFIC" else False,
            -float(f.get("exact_hit_ratio", 0.0)),
            -float(f.get("final_score", 0.0)),
            -int(f.get("turn_id", 0)),
        ),
    )
    return ordered[:top_n], empty_reason


def _search_rules_exact_and_versions(
    store,
    qplan: QueryPlan,
    *,
    user_id: str,
    agent_id: str,
    session_id: str | None,
    as_of: float | None,
    packing_mode: str,
    top_n: int = 24,
) -> tuple[list[dict], str | None]:
    """Precision-gated exact identifier & 8-type version retrieval directly over ``memory_rules``."""
    include_sup = not qplan.exclude_superseded
    candidates_by_id: dict[str, dict] = {}
    empty_reason: str | None = None

    if qplan.versions:
        ver_keys: set[str] = set()
        for v in qplan.versions:
            ver_keys.add(version_key(v.numeric_tuple[: min(2, v.precision_depth)]))
            if v.qualifier_op != "==":
                ver_keys.add(version_key(v.numeric_tuple[:1]))
            ver_keys.add("version-range:" + v.product_family)
        rule_hits = store.search_rule_identifiers(
            ver_keys,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_sup,
            ident_types=("version_precision",),
            top_n=top_n * 2,
        )
        is_compare = compares_versions(qplan.query)
        for row in rule_hits:
            if as_of is not None:
                if row.get("valid_from") is not None and float(row["valid_from"]) > float(as_of):
                    continue
                if row.get("expires_at") is not None and float(row["expires_at"]) <= float(as_of):
                    continue
            clean = strip_step_tags(row.get("plain") or row.get("text") or "")
            f_vers = extract_versions(clean)
            if not f_vers:
                continue
            best_conf = 0.0
            best_grade = ""
            best_pre = False
            conflict = False
            for qv in qplan.versions:
                q_best = 0.0
                for fv in f_vers:
                    m = score_version_match(qv, fv)
                    if m.confidence > q_best:
                        q_best = float(m.confidence)
                        best_grade = m.match_type
                        best_pre = bool(fv.prerelease)
                if q_best <= 0.0:
                    conflict = True
                best_conf = max(best_conf, q_best)
            if not is_compare and not qplan.is_historical and (conflict or best_conf <= 0.0):
                continue
            cand = dict(row)
            if packing_mode == "token_budget":
                cand = _compact_evidence(qplan.query, cand)
            cand["version_confidence"] = best_conf
            cand["version_grade"] = best_grade
            cand["version_prerelease"] = best_pre
            cand["exact_ident_hit"] = best_conf > 0.0
            cand["exact_hit_ratio"] = 1.0 if best_conf > 0.0 else 0.0
            cand["ce_score"] = max(0.60, best_conf)
            cand["final_score"] = max(0.60, best_conf)
            candidates_by_id[cand["id"]] = cand
        if not candidates_by_id and not qplan.is_historical and not is_compare:
            empty_reason = "no_exact_version"

    non_ver_idents = [item for item in qplan.identifiers if item.ident_type != "version"]
    if non_ver_idents and empty_reason is None:
        ident_norms = [item.ident_norm for item in non_ver_idents]
        rule_hits = store.search_rule_identifiers(
            ident_norms,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=include_sup,
            top_n=top_n,
        )
        for row in rule_hits:
            if as_of is not None:
                if row.get("valid_from") is not None and float(row["valid_from"]) > float(as_of):
                    continue
                if row.get("expires_at") is not None and float(row["expires_at"]) <= float(as_of):
                    continue
            rid = row["id"]
            ratio = min(1.0, float(row.get("exact_ident_hit", 1)) / max(1, len(non_ver_idents)))
            if rid in candidates_by_id:
                candidates_by_id[rid]["exact_ident_hit"] = True
                candidates_by_id[rid]["exact_hit_ratio"] = max(candidates_by_id[rid]["exact_hit_ratio"], ratio)
                candidates_by_id[rid]["final_score"] += 0.35 * ratio
            else:
                cand = dict(row)
                if packing_mode == "token_budget":
                    cand = _compact_evidence(qplan.query, cand)
                cand["exact_ident_hit"] = True
                cand["exact_hit_ratio"] = ratio
                cand["ce_score"] = 0.78 + 0.20 * ratio
                cand["final_score"] = 0.78 + 0.35 * ratio
                candidates_by_id[rid] = cand
        if not candidates_by_id:
            empty_reason = "no_exact_identifier"

    ordered = sorted(
        candidates_by_id.values(),
        key=lambda f: (
            -float(f.get("version_confidence", 0.0)),
            bool(f.get("version_prerelease")) if f.get("version_grade") == "CONTAINED_SPECIFIC" else False,
            -float(f.get("exact_hit_ratio", 0.0)),
            -float(f.get("final_score", 0.0)),
            f["id"],
        ),
    )
    return ordered[:top_n], empty_reason


def _matches_recall_filter(item: dict, flt: RecallFilter | None) -> bool:
    if flt is None:
        return True
    # Allow raw_turns to satisfy memory_types=("fact",) queries while respecting explicit scope/time filters
    eff_item = item
    if flt.memory_types is not None and item.get("memory_type") == "raw_turn" and "fact" in flt.memory_types:
        eff_item = {**item, "memory_type": "fact"}
    return flt.matches(eff_item)


def unified_recall(
    engine,
    episodes: EpisodeLog,
    ledger: UnifiedFactLedger,
    query: str,
    *,
    supersede: SlotSupersedeTracker | None = None,
    user_id: str = "default",
    agent_id: str = "default",
    session_id: str | None = None,
    scope_chain: ScopeChain | None = None,
    reference_time: float | None = None,
    mode: str = "reconstructive",
    token_budget: int = 2048,
    top_k: int | None = None,
    packing_mode: str | None = None,
    include_cold: bool = False,
    filters: RecallFilter | None = None,
    config: RecallConfig | None = None,
    plan: QueryPlan | None = None,
    _trace: list[dict] | None = None,
) -> dict:
    """Execute Raw-First unified recall directly over the 6-table RawFirstStore."""
    t_start = time.perf_counter()
    cfg = config or RecallConfig()
    if plan is not None:
        qplan = plan
    else:
        qplan = build_query_plan(query, reference_time=reference_time, config=cfg)
        qplan = plan_with_llm_if_needed(qplan, getattr(engine, "llm", None), reference_time=reference_time)
    scope = (user_id, agent_id, session_id)
    effective_top_k = top_k if top_k is not None else (35 if packing_mode == "token_budget" or mode == "reconstructive" else 10)
    effective_packing = packing_mode or ("token_budget" if top_k is None else "top_k")
    eff_as_of = None if qplan.is_historical else (filters.as_of if (filters is not None and filters.as_of is not None) else reference_time)

    # 0. Fast casual greeting bypass (0 LLM, <0.05ms)
    if (
        filters is None
        and getattr(engine, "enable_casual_bypass", True)
        and is_greeting(query)
        and not qplan.identifiers
        and not qplan.versions
        and route_query(query, ()) == CASUAL
    ):
        return {
            "route": CASUAL,
            "hits": [],
            "ranked": [],
            "outer": [],
            "inner": [],
            "belt": [],
            "drilldown_turns": [],
            "temporal_intent": vars(qplan.temporal),
            "gate_stats": {"candidate_count": 0, "max_ce_score": 0.0, "tau_abs": 0.12, "empty_reason": "casual", "bipolar_enabled": cfg.enable_bipolar},
            "matched_entities": [],
            "packing_mode": effective_packing,
            "epistemic_scopes": None,
            "validity_as_of": eff_as_of,
            "empty_retrieval": True,
            "empty_recall": True,
            "parsed_query": qplan.parsed,
            "context": "",
            "retrieval_ms": (time.perf_counter() - t_start) * 1000.0,
            "scope": {"user_id": user_id, "agent_id": agent_id, "session_id": session_id},
            "query_plan": qplan,
            "episode_fallback_turns": [],
        }

    parsed_q = dict(qplan.parsed)
    if qplan.is_historical:
        parsed_q["query_type"] = "TIME_TRAVEL"
    result = {
        "route": "TASK_RAW_FIRST",
        "hits": [],
        "ranked": [],
        "outer": [],
        "inner": [],
        "belt": [],
        "drilldown_turns": [],
        "temporal_intent": vars(qplan.temporal),
        "gate_stats": {"candidate_count": 0, "max_ce_score": 0.0, "tau_abs": 0.12, "empty_reason": None, "bipolar_enabled": cfg.enable_bipolar},
        "matched_entities": [],
        "packing_mode": effective_packing,
        "epistemic_scopes": filters.scopes if filters is not None else None,
        "validity_as_of": eff_as_of,
        "empty_retrieval": True,
        "empty_recall": True,
        "parsed_query": parsed_q,
        "context": "",
        "retrieval_ms": 0.0,
        "scope": {"user_id": user_id, "agent_id": agent_id, "session_id": session_id},
    }

    # 1. Check whether structured rules/beliefs exist in memory_rules (O(1) indexed probe!)
    has_structured = engine.store.has_structured_facts(user_id=user_id, agent_id=agent_id)
    ranked: list[dict] = []
    historical_filter = bool(
        filters is not None
        and (filters.time_start is not None or filters.time_end is not None or filters.historical_window is not None)
    )
    eff_include_superseded = (not qplan.exclude_superseded) or historical_filter

    if has_structured and not qplan.identifiers and not qplan.versions:
        rule_hits = engine.store.search_rules_hybrid(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            include_superseded=eff_include_superseded,
            include_cold=include_cold,
            as_of=eff_as_of,
            top_n=max(effective_top_k, 30),
        )
        if filters is not None:
            rule_hits = [r for r in rule_hits if _matches_recall_filter(r, filters)]
        if rule_hits:
            max_rrf = max((float(r.get("rule_rrf_score") or 0.0) for r in rule_hits), default=1.0) or 1.0
            for r in rule_hits:
                r["rrf_norm"] = float(r.get("rule_rrf_score") or 0.0) / max_rrf
            reranker = getattr(engine, "reranker", None)
            if reranker is not None:
                ce_scores = reranker.score(query, rule_hits)
                for r, sc in zip(rule_hits, ce_scores):
                    r["ce_score"] = float(sc)
                    r["final_score"] = 0.65 * float(sc) + 0.35 * float(r["rrf_norm"])
            rule_hits = [
                r for r in rule_hits
                if float(r.get("ce_score") or 0.0) >= 0.08 or float(r.get("vector_score") or 0.0) >= 0.25 or r.get("bm25_score") is not None
            ]
            rule_hits.sort(key=lambda r: (-float(r.get("final_score") or 0.0), r["id"]))
            for r in rule_hits:
                if effective_packing == "token_budget":
                    r = _compact_evidence(query, r)
                ranked.append(r)

    # 1b. Exact Identifier & 8-Type Version Precision Channel over BOTH raw_turns & memory_rules
    if qplan.identifiers or qplan.versions:
        raw_exact, raw_empty_reason = _search_raw_turns_exact_and_versions(
            engine.store,
            qplan,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            as_of=eff_as_of,
            packing_mode=effective_packing,
            top_n=max(effective_top_k, 24),
        )
        rule_exact: list[dict] = []
        rule_empty_reason: str | None = None
        if has_structured:
            rule_exact, rule_empty_reason = _search_rules_exact_and_versions(
                engine.store,
                qplan,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                as_of=eff_as_of,
                packing_mode=effective_packing,
                top_n=max(effective_top_k, 24),
            )
        combined_exact = [item for item in (*rule_exact, *raw_exact) if _matches_recall_filter(item, filters)]
        if combined_exact:
            seen_ids: set[str] = set()
            deduped: list[dict] = []
            for item in combined_exact:
                if item["id"] not in seen_ids:
                    deduped.append(item)
                    seen_ids.add(item["id"])
            deduped.sort(
                key=lambda f: (
                    -float(f.get("version_confidence", 0.0)),
                    bool(f.get("version_prerelease")) if f.get("version_grade") == "CONTAINED_SPECIFIC" else False,
                    -float(f.get("exact_hit_ratio", 0.0)),
                    -float(f.get("final_score", 0.0)),
                    f["id"],
                )
            )
            ranked = deduped
            result["gate_stats"] = {**(result.get("gate_stats") or {}), "empty_reason": None}
        else:
            empty_reason = rule_empty_reason or raw_empty_reason
            if empty_reason in {"no_exact_version", "no_exact_identifier"}:
                result["gate_stats"] = {**(result.get("gate_stats") or {}), "empty_reason": empty_reason}
                return {**result, "ranked": [], "empty_recall": True, "query_plan": qplan, "episode_fallback_turns": []}

    # Preserve strict precision gate when exact/version failed across both layers
    empty_reason = (result.get("gate_stats") or {}).get("empty_reason")
    if empty_reason in {"no_exact_version", "no_exact_identifier"}:
        return {**result, "query_plan": qplan, "episode_fallback_turns": []}

    # Pre-fetch slot-level supersede sets so both structured rules/facts & raw_turns respect active updates
    superseded_ids: set[str] = set()
    superseding_ids: set[str] = set()
    if cfg.enable_slot_supersede and supersede is not None:
        superseded_ids = supersede.superseded_fact_ids(user_id=user_id, agent_id=agent_id)
        superseding_ids = supersede.superseding_fact_ids(user_id=user_id, agent_id=agent_id)

    # 2. First-Class Parallel `raw_turns` Hybrid RRF Channel (BM25 + Dense Cosine RRF + optional LLM Planner sub-queries)
    episode_fallback_turns: list[dict] = []
    if cfg.enable_episode_fts and not qplan.identifiers and not qplan.versions:
        embedder_obj = getattr(engine.store, "embedder", None)
        ep_hits = episodes.search_hybrid_rrf(
            query,
            embedder=embedder_obj,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            reference_time=reference_time,
            include_superseded=eff_include_superseded,
            as_of=eff_as_of,
            preference_query=bool(qplan.parsed.get("preference_query")),
            top_n=50,
            rrf_k=60,
        )
        # Fuse optional LLM Planner sub-queries / expanded terms via RRF when present
        extra_queries = list(qplan.sub_queries)
        if qplan.expanded_terms and len(extra_queries) < 3:
            extra_queries.append(f"{query} {' '.join(qplan.expanded_terms)}")
        if extra_queries:
            fused_ep_scores: dict[int, float] = {}
            fused_ep_rows: dict[int, dict] = {}
            for rk, h in enumerate(ep_hits, start=1):
                tid = int(h["turn_id"])
                fused_ep_scores[tid] = float(h.get("turn_rrf_score") or 0.0) + 1.0 / (60.0 + rk)
                fused_ep_rows[tid] = h
            for sub_q in extra_queries[:3]:
                sub_hits = episodes.search_hybrid_rrf(
                    sub_q,
                    embedder=embedder_obj,
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    reference_time=reference_time,
                    include_superseded=eff_include_superseded,
                    as_of=eff_as_of,
                    preference_query=bool(qplan.parsed.get("preference_query")),
                    top_n=30,
                    rrf_k=60,
                )
                for rk, h in enumerate(sub_hits, start=1):
                    tid = int(h["turn_id"])
                    fused_ep_scores[tid] = fused_ep_scores.get(tid, 0.0) + 0.65 / (60.0 + rk)
                    if tid not in fused_ep_rows:
                        fused_ep_rows[tid] = h
            ep_hits = []
            for tid, sc in sorted(fused_ep_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:50]:
                row = dict(fused_ep_rows[tid])
                row["turn_rrf_score"] = sc
                ep_hits.append(row)
        if filters is not None and ep_hits:
            filtered_ep: list[dict] = []
            for h in ep_hits:
                role = str(h.get("role") or "user")
                ep_scope = "experience" if role in {"assistant", "tool"} else "world"
                probe = {
                    "memory_type": "raw_turn",
                    "epistemic_scope": ep_scope,
                    "event_time_start": float(h.get("event_ts") or 0.0),
                    "valid_from": h.get("valid_from"),
                    "expires_at": h.get("expires_at"),
                }
                if _matches_recall_filter(probe, filters):
                    filtered_ep.append(h)
            ep_hits = filtered_ep
        if ep_hits:
            turn_ids = [int(h["turn_id"]) for h in ep_hits]
            if _trace is not None:
                _trace.append({"episode_fts_turn_ids": turn_ids})

            active_t2f: dict[int, list[str]] = {}
            superseded_turn_ids: set[int] = set()
            if has_structured:
                active_t2f = engine.store.facts_for_turn_ids(
                    turn_ids,
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    include_superseded=eff_include_superseded,
                    include_cold=include_cold or qplan.is_historical,
                )
                if not eff_include_superseded or not (include_cold or qplan.is_historical):
                    all_t2f = engine.store.facts_for_turn_ids(
                        turn_ids,
                        user_id=user_id,
                        agent_id=agent_id,
                        session_id=session_id,
                        include_superseded=True,
                        include_cold=True,
                    )
                    for tid, all_fids in all_t2f.items():
                        if not all_fids:
                            continue
                        live_fids = [fid for fid in active_t2f.get(tid, ()) if fid not in superseded_ids]
                        if not live_fids:
                            superseded_turn_ids.add(tid)

            if not eff_include_superseded:
                for hit in ep_hits:
                    tid = int(hit["turn_id"])
                    if hit.get("status") == "superseded" or f"turn:{tid}" in superseded_ids:
                        superseded_turn_ids.add(tid)

            # Fast zero-overhead path when no structured facts/rules exist in this scope
            if not ranked and not active_t2f:
                raw_ranked: list[dict] = []
                for idx, hit in enumerate(ep_hits):
                    tid = int(hit["turn_id"])
                    if tid in superseded_turn_ids:
                        continue
                    cand = _make_raw_turn_candidate(
                        hit,
                        user_id=user_id,
                        agent_id=agent_id,
                        query=query,
                        packing_mode=effective_packing if idx < 25 else "top_k",
                    )
                    cand["fused_rrf_score"] = float(hit.get("turn_rrf_score") or 0.0)
                    raw_ranked.append(cand)
                ranked = raw_ranked
                if effective_packing == "top_k":
                    ranked = ranked[:effective_top_k]
                else:
                    ranked = _fit_context(ranked, max(effective_top_k, 50), token_budget)
            else:
                # Fuse structured rules/beliefs/facts with first-class raw_turns hybrid RRF
                pinned_core: list[dict] = []
                normal_core: list[dict] = []
                pinned_turn_ids: set[int] = set()
                for item in ranked:
                    if _is_pinned(item):
                        pinned_core.append(dict(item))
                        for tid in item.get("source_turn_ids") or ():
                            pinned_turn_ids.add(int(tid))
                    else:
                        normal_core.append(dict(item))

                rrf_k = 60.0
                w_core = 0.35
                w_core_distilled = 1.65
                w_turn = 1.0
                q_stems = stem_terms(query)

                fused_scores: dict[str, float] = {}
                orig_order: dict[str, int] = {}
                items_by_id: dict[str, dict] = {}
                tid_to_core_id: dict[int, str] = {}

                for core_rank, fact in enumerate(normal_core, start=1):
                    fid = fact["id"]
                    items_by_id[fid] = fact
                    is_distilled = (
                        fact.get("memory_type") in {"procedural", "observation"}
                        or fact.get("kind") in {"rule", "belief"}
                        or fact.get("epistemic_scope") == "opinion"
                        or bool(fact.get("preference_priority"))
                    )
                    ce_val = float(fact.get("ce_score") or 0.0)
                    if is_distilled:
                        # Scale distilled belief/rule weight by calibrated relevance so low-relevance
                        # distilled rows never crowd out top Raw-First turns when facts table is sparse
                        wc = w_core_distilled * min(1.0, max(0.15, ce_val / 0.35))
                    else:
                        wc = w_core
                    fused_scores[fid] = wc / (rrf_k + core_rank)
                    orig_order[fid] = core_rank
                    # Distilled multi-turn beliefs/rules stand on their own; don't shadow underlying raw turns
                    if not is_distilled:
                        for tid in fact.get("source_turn_ids") or ():
                            itid = int(tid)
                            if itid not in tid_to_core_id:
                                tid_to_core_id[itid] = fid

                missing_fids: list[str] = []
                seen_missing: set[str] = set()
                for hit in ep_hits:
                    tid = int(hit["turn_id"])
                    if tid in superseded_turn_ids or tid in pinned_turn_ids or tid in tid_to_core_id:
                        continue
                    for fid in active_t2f.get(tid, ()):
                        if fid not in items_by_id and fid not in superseded_ids and fid not in seen_missing:
                            seen_missing.add(fid)
                            missing_fids.append(fid)

                hydrated_by_id: dict[str, dict] = {}
                if missing_fids:
                    for row in engine.store.facts_by_ids(missing_fids, scope=scope):
                        if not eff_include_superseded and (row.get("status") != "active" or row["id"] in superseded_ids):
                            continue
                        if filters is not None and not _matches_recall_filter(row, filters):
                            continue
                        if row.get("memory_type") in {"procedural", "observation"} or row.get("epistemic_scope") == "opinion":
                            continue
                        h = dict(row)
                        if effective_packing == "token_budget":
                            h = _compact_evidence(query, h)
                        h.setdefault("ce_score", 0.35)
                        h.setdefault("final_score", 0.0)
                        h.setdefault("rrf_norm", 0.0)
                        h.setdefault("exact_hit_ratio", 0.0)
                        h.setdefault("exact_ident_hit", False)
                        h.setdefault("version_mismatch", False)
                        hydrated_by_id[h["id"]] = h

                next_order = len(normal_core) + 1
                for hit in ep_hits:
                    tid = int(hit["turn_id"])
                    if tid in superseded_turn_ids:
                        continue
                    t_score = w_turn * float(hit.get("turn_rrf_score") or 0.0)
                    if tid in pinned_turn_ids:
                        for p in pinned_core:
                            if tid in (p.get("source_turn_ids") or ()):
                                p["episode_fts_hit"] = True
                        continue

                    raw_clean = strip_step_tags(hit.get("text") or "").strip()
                    raw_overlap = len(q_stems & stem_terms(raw_clean)) if q_stems else 0

                    if tid in tid_to_core_id:
                        cid = tid_to_core_id[tid]
                        fused_scores[cid] = fused_scores.get(cid, 0.0) + t_score
                        target = items_by_id[cid]
                        target["episode_fts_hit"] = True
                        target["turn_rrf_score"] = float(hit.get("turn_rrf_score") or 0.0)
                        if (
                            raw_clean
                            and target.get("memory_type") == "fact"
                            and raw_overlap > len(q_stems & stem_terms(target.get("plain") or target.get("text") or ""))
                        ):
                            target["plain"] = raw_clean
                            target["text"] = _compact_evidence(query, {**target, "text": raw_clean})["text"] if effective_packing == "token_budget" else raw_clean
                        continue

                    live_fids = [fid for fid in active_t2f.get(tid, ()) if fid in hydrated_by_id]
                    best_fact = None
                    best_fact_overlap = -1
                    for fid in live_fids:
                        cand_f = hydrated_by_id[fid]
                        ov = len(q_stems & stem_terms(cand_f.get("plain") or cand_f.get("text") or "")) if q_stems else 0
                        if ov > best_fact_overlap:
                            best_fact_overlap = ov
                            best_fact = cand_f

                    if best_fact is not None and best_fact_overlap >= raw_overlap:
                        fid = best_fact["id"]
                        if fid not in items_by_id:
                            best_fact["episode_fts_hit"] = True
                            best_fact["turn_rrf_score"] = float(hit.get("turn_rrf_score") or 0.0)
                            items_by_id[fid] = best_fact
                            fused_scores[fid] = t_score
                            orig_order[fid] = next_order
                            next_order += 1
                        else:
                            fused_scores[fid] = max(fused_scores[fid], fused_scores.get(fid, 0.0) + 0.5 * t_score)
                    else:
                        raw_cand = _make_raw_turn_candidate(
                            hit,
                            user_id=user_id,
                            agent_id=agent_id,
                            query=query,
                            packing_mode=effective_packing,
                        )
                        if best_fact is not None:
                            if best_fact.get("occurrence_start") is not None and raw_cand.get("occurrence_start") is None:
                                raw_cand["occurrence_start"] = best_fact["occurrence_start"]
                                raw_cand["occurrence_end"] = best_fact.get("occurrence_end")
                        cid = raw_cand["id"]
                        if cid not in items_by_id:
                            items_by_id[cid] = raw_cand
                            fused_scores[cid] = t_score
                            orig_order[cid] = next_order
                            next_order += 1

                sorted_ids = sorted(items_by_id.keys(), key=lambda cid: (-fused_scores[cid], orig_order[cid]))
                fused_normal: list[dict] = []
                for cid in sorted_ids:
                    item = items_by_id[cid]
                    item["final_score"] = max(float(item.get("final_score") or 0.0), fused_scores[cid])
                    item["fused_rrf_score"] = fused_scores[cid]
                    fused_normal.append(item)

                ranked = [*pinned_core, *fused_normal]
                if ranked and _TABOO_QUERY_RE.search(query or ""):
                    taboo_pre = [
                        f for f in ranked
                        if (f.get("is_taboo") or f.get("is_constraint") or f.get("salience_tag") == "taboo")
                        and f.get("memory_type") != "observation"
                    ]
                    if taboo_pre:
                        t_ids_pre = {f["id"] for f in taboo_pre}
                        ranked = [*taboo_pre, *(f for f in ranked if f["id"] not in t_ids_pre)]
                if effective_packing == "top_k":
                    ranked = ranked[:effective_top_k]
                else:
                    ranked = _fit_context(ranked, max(effective_top_k, 50), token_budget)

    # 3. M2 Query-Time `explicit_as_of` Filter (point-in-time historical view, backfill-safe)
    if qplan.explicit_as_of is not None:
        cutoff = float(qplan.explicit_as_of)
        ranked = [
            f for f in ranked
            if _fact_validity_start(f) <= cutoff and (f.get("valid_until") is None or float(f["valid_until"]) > cutoff)
        ]

    # 4. M2 Query-Time Time-Window Constraint Boost (true closed calendar-interval overlap)
    win_start, win_end = qplan.time_window
    if (win_start is not None or win_end is not None) and not qplan.identifiers and not qplan.versions and len(ranked) > 1:
        def _in_window(fact: dict) -> bool:
            f_start, f_end = _fact_effective_span(fact)
            if win_start is not None and f_end < win_start:
                return False
            if win_end is not None and f_start > win_end:
                return False
            return True

        in_win = [f for f in ranked if _is_pinned(f) or _in_window(f)]
        out_win = [f for f in ranked if not _is_pinned(f) and not _in_window(f)]
        if in_win:
            ranked = [*in_win, *out_win]

    # 5. M2 Slot-Level Supersede State Filter & Cross-Session Update Dominance
    if not eff_include_superseded:
        ranked = [
            f for f in ranked
            if f.get("status") != "superseded" and f["id"] not in superseded_ids
        ]
        # Lift active superseding latest facts cleanly ahead of older same-slot/same-topic peers
        if superseding_ids:
            for idx, fact in enumerate(ranked):
                if fact["id"] in superseding_ids:
                    fact["is_superseding_latest"] = True
                    fact["temporal_role"] = "latest"
            # Move any superseding latest fact in top-12 up to slot 0/1 if it matches >= 2 query stems
            q_stems_up = stem_terms(query)
            if q_stems_up and not qplan.is_temporal:
                promoted = [
                    f for f in ranked[:12]
                    if f.get("is_superseding_latest") and len(q_stems_up & stem_terms(f.get("plain") or f.get("text") or "")) >= 2
                ]
                if promoted:
                    p_ids = {f["id"] for f in promoted}
                    pinned_head = [f for f in ranked if _is_pinned(f) and f["id"] not in p_ids]
                    pin_ids = {f["id"] for f in pinned_head}
                    rest_tail = [f for f in ranked if f["id"] not in p_ids and f["id"] not in pin_ids]
                    ranked = [*pinned_head, *promoted, *rest_tail]
        if cfg.enable_slot_supersede:
            ranked = _resolve_cross_session_updates(ranked, query, qplan)

    # 5b. M3 Entity-Graph Enumeration & Coverage-First Distinct-Session Packing (aggregate / multi-hop)
    if (
        cfg.enable_graph_enum
        and (qplan.is_aggregate_query or qplan.is_multi_hop_query)
        and not qplan.identifiers
        and not qplan.versions
        and not any(f.get("is_superseding_latest") or f.get("is_update_latest") for f in ranked[:5])
    ):
        existing_ids = {f["id"] for f in ranked}
        enumerated = enumerate_entity_graph_candidates(
            engine,
            episodes,
            query,
            scope=scope,
            existing_ids=existing_ids,
            exclude_superseded=not eff_include_superseded,
            include_cold=include_cold or qplan.is_historical,
            packing_mode=effective_packing,
        )
        if enumerated:
            ranked = [*ranked, *enumerated]
        ranked = coverage_first_session_pack(
            ranked,
            query,
            is_aggregate=qplan.is_aggregate_query,
            is_multi_hop=qplan.is_multi_hop_query,
            pinned_fn=_is_pinned,
        )
        if effective_packing == "top_k":
            ranked = ranked[:effective_top_k]
        else:
            ranked = _fit_context(ranked, max(effective_top_k, 50), token_budget)

    # 6. Enrich with unified fact metadata (scope_key, override_key, staleness)
    meta_by_id = ledger.meta_map([f["id"] for f in ranked])
    for fact in ranked:
        meta = meta_by_id.get(fact["id"])
        if meta:
            fact["kind"] = meta["kind"]
            fact["scope_key"] = meta.get("scope_key", "global")
            fact["override_key"] = meta.get("override_key", "")
            fact["vfs_path"] = meta["vfs_path"]
            fact["index_summary"] = meta["index_summary"]
            fact["verification_status"] = meta["verification_status"]
            fact["salience_tag"] = meta["salience_tag"]
            fact["always_active"] = meta["always_active"]
            fact["staleness_status"] = meta.get("staleness_status", "fresh")
            fact["stale_reason"] = meta.get("stale_reason", "")
        else:
            fact.setdefault("kind", "rule" if fact.get("memory_type") == "procedural" else "world")
            fact.setdefault("scope_key", f"user:{user_id}" if user_id else "global")
            fact.setdefault("override_key", "")
            fact.setdefault("verification_status", "verified")
            fact.setdefault("always_active", False)
            fact.setdefault("staleness_status", "fresh")
            fact.setdefault("stale_reason", "")

    # 6b. Hierarchical Scope Chain Filtering & Precedence Resolution (project/repo overrides user/global)
    eff_scope_chain = ScopeChain.coerce(scope_chain)
    overridden_by_scope: list[dict] = []
    if eff_scope_chain is not None:
        ranked, overridden_by_scope = apply_scope_precedence(ranked, eff_scope_chain, suppress_overridden=True)

    # 6c. Constraint/Taboo Priority Lift: when query asks for exceptions/taboos/allergies/constraints,
    # promote matching active taboo/constraint memories ahead of high-frequency routine chatter.
    if ranked and _TABOO_QUERY_RE.search(query or ""):
        taboo_hits = [
            f for f in ranked
            if (f.get("is_taboo") or f.get("is_constraint") or f.get("salience_tag") == "taboo")
            and f.get("memory_type") != "observation"
        ]
        if taboo_hits:
            t_ids = {f["id"] for f in taboo_hits}
            for f in taboo_hits:
                f["zone"] = "INNER"
                f["final_score"] = max(float(f.get("final_score") or 0.0), 0.95)
                f["ce_score"] = max(float(f.get("ce_score") or 0.0), 0.95)
            non_taboo = [f for f in ranked if f["id"] not in t_ids]
            for f in non_taboo:
                if int(f.get("mention_count") or 1) >= 2:
                    f["zone"] = "BELT"
                f["final_score"] = min(float(f.get("final_score") or 0.0), 0.25)
            ranked = [*taboo_hits, *non_taboo]

    # 7. M2 Demoted Recency Tie-Breaker: ONLY breaks near-ties (<=5% gap) on non-historical, non-temporal queries!
    if qplan.allow_recency_tiebreak and len(ranked) >= 2:
        for i in range(min(len(ranked) - 1, 9)):
            a, b = ranked[i], ranked[i + 1]
            if _is_pinned(a) or _is_pinned(b):
                continue
            sa = float(a.get("final_score") or 0.0)
            sb = float(b.get("final_score") or 0.0)
            if sa > 0 and sb > 0 and abs(sa - sb) / max(sa, sb) <= 0.05:
                wa = (1.0 if a.get("verification_status") == "verified" else 0.85) * _recency_weight(_fact_mention_ts(a), qplan.as_of)
                wb = (1.0 if b.get("verification_status") == "verified" else 0.85) * _recency_weight(_fact_mention_ts(b), qplan.as_of)
                if wb > wa + 0.05:
                    ranked[i], ranked[i + 1] = b, a

    return {
        **result,
        "ranked": ranked,
        "empty_retrieval": not ranked,
        "empty_recall": not ranked and not episode_fallback_turns,
        "retrieval_ms": (time.perf_counter() - t_start) * 1000.0,
        "query_plan": qplan,
        "scope_chain": eff_scope_chain.as_list() if eff_scope_chain is not None else None,
        "scope_overridden": [
            {"id": item["id"], "scope_key": item["scope_key"], "overridden_by_scope": item.get("overridden_by_scope")}
            for item in overridden_by_scope
        ],
        "episode_fallback_turns": episode_fallback_turns[:6],
    }
