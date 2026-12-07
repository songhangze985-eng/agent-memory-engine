"""Single unified context assembly driven purely by declarative MemoryProfile configuration."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from typing import Literal

from agentmem_core.assembler import assemble_context
from agentmem_core.chrono import date_iso
from agentmem_core.core.facts import UnifiedFactLedger
from agentmem_core.core.profiles import MemoryProfile, load_profile
from agentmem_core.core.scopes import ScopeChain
from agentmem_core.core.supersede import SlotSupersedeTracker
from agentmem_core.textutil import resolve_token_counter, strip_step_tags, trim_to_token_budget
from agentmem_core.views.profile import ProfileView
from agentmem_core.views.vfs import VFSView

_ANAPHORA_CUE = re.compile(
    r"\b(?:it|that|this|those|these|one|ones|same|yes|yeah|yep|sure|he|she|they|him|her|them|there|too|either|instead)\b|"
    r"那个|这个|它|他|她|他们|是的|对的|也是|一样",
    re.I,
)


def _apply_stale_policy(ranked: list[dict], policy: str) -> tuple[list[dict], list[str]]:
    """Enforce profile's declarative stale_policy ('exclude' | 'demote' | 'warn')."""
    excluded: list[str] = []
    fresh: list[dict] = []
    stale_items: list[dict] = []
    for fact in ranked:
        if fact.get("staleness_status") == "stale":
            if policy == "exclude":
                excluded.append(str(fact["id"]))
                continue
            annotated = dict(fact)
            reason = annotated.get("stale_reason") or "anchor_drifted"
            prefix = f"[STALE: {reason}] "
            if not str(annotated.get("plain", "")).startswith("[STALE:"):
                annotated["plain"] = prefix + str(annotated.get("plain", ""))
            if not str(annotated.get("text", "")).startswith("[STALE:"):
                annotated["text"] = prefix + str(annotated.get("text", annotated.get("plain", "")))
            stale_items.append(annotated)
        else:
            fresh.append(fact)
    if policy == "demote":
        return [*fresh, *stale_items], excluded
    if policy == "warn":
        # Preserve rank order while carrying [STALE: ...] warning annotations
        by_id = {f["id"]: f for f in stale_items}
        return [by_id.get(f["id"], f) for f in ranked], excluded
    return fresh, excluded


def unified_assemble(
    store,
    ledger: UnifiedFactLedger,
    vfs_view: VFSView,
    profile_view: ProfileView,
    recall_result: dict,
    *,
    supersede: SlotSupersedeTracker | None = None,
    query: str,
    user_id: str = "default",
    agent_id: str = "default",
    session_id: str | None = None,
    scope_chain: ScopeChain | None = None,
    token_budget: int = 2048,
    drilldown_top_n: int = 2,
    drilldown_window: int = 0,
    disclosure: Literal["full", "progressive"] | None = None,
    profile: str | Path | MemoryProfile = "conversational",
    workspace=None,
    recent=(),
    token_counter=None,
) -> dict:
    """Unify reconstructive coverage-first assembly and progressive disclosure with strict hard token caps."""
    spec = load_profile(profile)
    eff_disclosure = disclosure or spec.disclosure
    exclude_stale = spec.stale_policy == "exclude"
    budget = max(0, int(token_budget))
    count_tokens, tokenizer_name = resolve_token_counter(token_counter)

    def _combined_tokens(pfx: str, dyn: str) -> int:
        if pfx and dyn:
            return count_tokens(f"{pfx}\n\n{dyn}")
        return count_tokens(pfx or dyn)

    def _hard_fit_dynamic(pfx: str, dyn: str) -> tuple[str, bool]:
        if not dyn:
            return "", False
        if _combined_tokens(pfx, dyn) <= budget:
            return dyn, False
        avail = max(0, budget - count_tokens(pfx))
        trimmed = trim_to_token_budget(dyn, avail, count_tokens)
        # Account for separator tokens ("\n\n") between prefix and dynamic if combined still exceeds budget
        while trimmed and _combined_tokens(pfx, trimmed) > budget:
            avail = max(0, avail - max(1, _combined_tokens(pfx, trimmed) - budget))
            trimmed = trim_to_token_budget(trimmed, avail, count_tokens)
        return trimmed, True

    prefix = profile_view.render_system_prefix(
        user_id=user_id,
        agent_id=agent_id,
        preload_paths=spec.preload_paths,
        preload_always_active=spec.preload_always_active,
        scope_chain=scope_chain,
        exclude_stale=exclude_stale,
    )
    prefix_tokens = count_tokens(prefix)
    was_truncated = False
    if prefix_tokens > budget:
        prefix = ""
        prefix_tokens = 0
        was_truncated = True

    filtered_ranked, excluded_stale_ids = _apply_stale_policy(
        list(recall_result.get("ranked") or ()),
        spec.stale_policy,
    )
    effective_recall = {
        **recall_result,
        "ranked": filtered_ranked,
        "excluded_stale_ids": excluded_stale_ids,
    }

    # Progressive disclosure mode: emit <=50-char index_summary list + optional outline under hard budget
    if eff_disclosure == "progressive":
        remaining = max(0, budget - prefix_tokens)
        outline_block = ""
        items: list[dict] = []
        used = 0

        if spec.include_directory_outline and remaining > 0:
            outline = vfs_view.tree_outline(
                "/",
                user_id=user_id,
                agent_id=agent_id,
                scope_chain=scope_chain,
                include_stale=not exclude_stale,
            )
            cand_outline = f"## Directory Outline (ls -R)\n{outline}"
            cost = count_tokens(cand_outline) + 2
            if cost <= remaining:
                outline_block = cand_outline
                used += cost

        summary_header = "## Relevant Memories (Progressive Disclosure — call read_note(path) for full detail)"
        header_cost = count_tokens(summary_header) + 1
        summary_entries: list[tuple[str, dict]] = []
        if remaining > used + header_cost:
            used += header_cost
            for fact in filtered_ranked:
                vpath = fact.get("vfs_path") or f"fact:{fact['id']}"
                summary = fact.get("index_summary") or fact.get("plain", "")[:50]
                kind = fact.get("kind", "world")
                vstat = fact.get("verification_status", "verified")
                skey = fact.get("scope_key")
                scope_tag = f"|{skey}" if skey else ""
                stale_tag = "|STALE" if fact.get("staleness_status") == "stale" else ""
                line = f"- [{vpath}] ({kind}|{vstat}{scope_tag}{stale_tag}) {summary}"
                cost = count_tokens(line) + 1
                if used + cost > remaining:
                    was_truncated = True
                    break
                used += cost
                item = {**fact, "kind": "fact", "text": summary, "evidence_id": f"fact:{fact['id']}"}
                summary_entries.append((line, item))

        def _render_prog(ob: str, entries: list[tuple[str, dict]]) -> str:
            parts: list[str] = []
            if ob:
                parts.append(ob)
            if entries:
                parts.append("\n".join([summary_header, *(ln for ln, _ in entries)]))
            return "\n\n".join(parts)

        dynamic = _render_prog(outline_block, summary_entries)
        while summary_entries and _combined_tokens(prefix, dynamic) > budget:
            summary_entries.pop()
            was_truncated = True
            dynamic = _render_prog(outline_block, summary_entries)
        if outline_block and _combined_tokens(prefix, dynamic) > budget:
            outline_block = ""
            was_truncated = True
            dynamic = _render_prog(outline_block, summary_entries)
        dynamic, trimmed_dyn = _hard_fit_dynamic(prefix, dynamic)
        was_truncated = was_truncated or trimmed_dyn

        items = [it for _, it in summary_entries]
        dyn_tokens = count_tokens(dynamic)
        final_total = _combined_tokens(prefix, dynamic)
        evidence_map = {item["evidence_id"]: item for item in items}
        return {
            **effective_recall,
            "system_prefix": prefix,
            "prefix_version": sha256(prefix.encode("utf-8")).hexdigest()[:12],
            "dynamic_memory": dynamic,
            "empty_recall": not items and not bool(outline_block),
            "disclosure": "progressive",
            "profile": spec.name,
            "scope_chain": scope_chain.as_list() if scope_chain else None,
            "items": items,
            "evidence_map": evidence_map,
            "evidence_turn_ids": [],
            "token_breakdown": {
                "system_prefix": prefix_tokens,
                "dynamic_memory": dyn_tokens,
                "total": final_total,
                "prefix_tokens": prefix_tokens,
                "facts_tokens": dyn_tokens,
                "drilldown_tokens": 0,
                "total_injected_tokens": final_total,
                "budget": budget,
                "budget_enforced": True,
                "tokenizer": tokenizer_name,
                "truncated": was_truncated,
            },
            "task_id": None,
            "task_status": workspace["status"] if workspace else None,
            "workspace_session_id": session_id or "default",
            "lexical_facet_coverage": {"facets": [], "covered": 0, "total": 0},
        }

    # Full mode: coverage-first reconstructive assembly + optional outline + L0 fallback turns (strict hard budget)
    remaining_for_dynamic = max(0, budget - prefix_tokens)
    outline_header = ""
    outline_header_tokens = 0
    if spec.include_directory_outline and remaining_for_dynamic > 0:
        outline = vfs_view.tree_outline(
            "/",
            user_id=user_id,
            agent_id=agent_id,
            scope_chain=scope_chain,
            include_stale=not exclude_stale,
        )
        if outline and "(empty)" not in outline:
            candidate_hdr = f"## Directory Outline (ls -R)\n{outline}"
            cost = count_tokens(candidate_hdr) + 2
            # Strictly bounded by remaining budget (never exceeds remaining_for_dynamic)
            outline_cap = min(remaining_for_dynamic, max(0, remaining_for_dynamic // 4))
            if cost <= outline_cap:
                outline_header = candidate_hdr
                outline_header_tokens = cost

    inner_budget = max(0, budget - outline_header_tokens)
    if inner_budget <= prefix_tokens:
        bundle = {
            "system_prefix": prefix,
            "prefix_version": sha256(prefix.encode("utf-8")).hexdigest()[:12],
            "dynamic_memory": "",
            "empty_recall": True,
            "items": [],
            "evidence_map": {},
            "evidence_turn_ids": [],
            "token_breakdown": {
                "system_prefix": prefix_tokens,
                "dynamic_memory": 0,
                "total": prefix_tokens,
                "prefix_tokens": prefix_tokens,
                "facts_tokens": 0,
                "drilldown_tokens": 0,
                "total_injected_tokens": prefix_tokens,
            },
            "gate_stats": effective_recall.get("gate_stats") or {},
            "lexical_facet_coverage": {"facets": [], "covered": 0, "total": 0},
        }
    else:
        bundle = assemble_context(
            store,
            effective_recall,
            prefix=prefix,
            token_budget=inner_budget,
            drilldown_top_n=drilldown_top_n,
            drilldown_window=drilldown_window,
            query=query,
            workspace=workspace,
            recent=recent,
        )

    items = list(bundle["items"])
    evidence_map = dict(bundle["evidence_map"])
    evidence_turn_ids = list(bundle["evidence_turn_ids"])
    dynamic = bundle["dynamic_memory"]
    total_tokens = prefix_tokens + count_tokens(dynamic)

    fallback_turns = list(effective_recall.get("episode_fallback_turns") or ())
    # Track (snippet, evidence_id, turn_id_or_None) so unified final trim stays consistent with items & evidence_map
    extra_entries: list[tuple[str, str, int | None]] = []
    seen_turns = set(evidence_turn_ids)
    seen_fact_ids = {item["id"] for item in items if item.get("kind") in {"fact", "observation"} and item.get("id")}
    for item in items:
        for tid in item.get("source_turn_ids") or ():
            seen_turns.add(int(tid))

    qplan = effective_recall.get("query_plan")
    if (
        supersede is not None
        and qplan is not None
        and (qplan.is_historical or qplan.change_direction_ask)
        and (qplan.explicit_as_of is None or qplan.change_direction_ask)
    ):
        chains = supersede.chain_for_facts(list(seen_fact_ids), user_id=user_id, agent_id=agent_id, scope_chain=scope_chain)
        for skey, members in chains.items():
            for member in members:
                fid = member["fact_id"]
                if fid in seen_fact_ids:
                    continue
                d_str = date_iso(member.get("event_ts") or member.get("event_time_start")) or ""
                tag = "[历史版本" + (f" {d_str}" if d_str else "") + "]"
                snippet = f"{tag} {strip_step_tags(member['plain']).strip()}"
                cost = count_tokens(snippet) + 1
                if total_tokens + outline_header_tokens + cost > budget:
                    continue
                seen_fact_ids.add(fid)
                ev_id = f"fact:{fid}"
                hist_item = {
                    "id": fid,
                    "kind": "fact",
                    "plain": member["plain"],
                    "text": snippet,
                    "status": member["status"],
                    "event_time_start": member["event_time_start"],
                    "mention_time": member["event_ts"],
                    "evidence_id": ev_id,
                    "historical_slot": skey,
                }
                extra_entries.append((snippet, ev_id, None))
                items.append(hist_item)
                evidence_map[ev_id] = hist_item
                total_tokens += cost
    for ep in fallback_turns:
        tid = int(ep["turn_id"])
        if tid in seen_turns:
            continue
        snippet = f"[L0 Turn {tid}] {ep['text']}"
        cost = count_tokens(snippet) + 1
        if total_tokens + outline_header_tokens + cost > budget:
            continue
        seen_turns.add(tid)
        evidence_turn_ids.append(tid)
        ev_id = f"turn:{tid}"
        ep_item = {**ep, "evidence_id": ev_id}
        extra_entries.append((snippet, ev_id, tid))
        items.append(ep_item)
        evidence_map[ev_id] = ep_item
        total_tokens += cost

    # Adaptive same-session turn_id +- 1 neighbor context expansion (bridges short/anaphoric replies & multi-hop context)
    if (
        hasattr(store, "get_turn_window")
        and items
        and (qplan is None or (not qplan.identifiers and not qplan.versions))
        and total_tokens + outline_header_tokens + 48 < budget
    ):
        complex_need = bool(
            qplan is not None
            and (
                qplan.is_multi_hop_query
                or qplan.is_aggregate_query
                or (qplan.parsed or {}).get("preference_query")
            )
        )
        anchor_tids: list[int] = []
        for item in items[:5]:
            tids_for_item = item.get("source_turn_ids") or ([item["turn_id"]] if item.get("turn_id") else [])
            if not tids_for_item:
                continue
            txt = strip_step_tags(item.get("plain") or item.get("text") or "").strip()
            if complex_need or len(txt) < 160 or _ANAPHORA_CUE.search(txt):
                tid0 = int(tids_for_item[0])
                if tid0 not in anchor_tids:
                    anchor_tids.append(tid0)
                if len(anchor_tids) >= 3:
                    break
        if anchor_tids:
            nb_rows = store.get_turn_window(anchor_tids, 1, user_id, agent_id, by_id=True, session_id=session_id)
            nb_added = 0
            for nb in nb_rows:
                ntid = int(nb["turn_id"])
                if ntid in seen_turns or nb.get("role") == "system":
                    continue
                ntext = strip_step_tags(nb.get("text") or "").strip()
                if not ntext:
                    continue
                sp = nb.get("speaker") or nb.get("role") or "user"
                snippet = f"[Context Neighbor Turn {ntid} ({sp})] {ntext}"
                cost = count_tokens(snippet) + 1
                if total_tokens + outline_header_tokens + cost > budget:
                    continue
                seen_turns.add(ntid)
                evidence_turn_ids.append(ntid)
                ev_id = f"turn:{ntid}"
                nb_item = {
                    "id": ev_id,
                    "turn_id": ntid,
                    "kind": "episode_turn",
                    "session_id": nb.get("session_id"),
                    "speaker": sp,
                    "role": nb.get("role", "user"),
                    "plain": ntext,
                    "text": ntext,
                    "source_turn_ids": [ntid],
                    "event_time_start": float(nb.get("event_ts") or 0.0),
                    "mention_time": float(nb.get("mention_time") if nb.get("mention_time") is not None else (nb.get("event_ts") or 0.0)),
                    "evidence_id": ev_id,
                    "neighbor_context": True,
                }
                extra_entries.append((snippet, ev_id, ntid))
                items.append(nb_item)
                evidence_map[ev_id] = nb_item
                total_tokens += cost
                nb_added += 1
                if nb_added >= 4:
                    break

    # Unified final hard budget enforcement under the target tokenizer (drop trailing extras -> outline -> trim dynamic)
    def _compose_full(hdr: str, base_dyn: str, extras: list[tuple[str, str, int | None]]) -> str:
        ext_txt = "\n".join(s for s, _, _ in extras)
        return "\n\n".join(p for p in (hdr, base_dyn, ext_txt) if p)

    final_dynamic = _compose_full(outline_header, dynamic, extra_entries)
    while extra_entries and _combined_tokens(prefix, final_dynamic) > budget:
        _, dropped_ev, dropped_tid = extra_entries.pop()
        evidence_map.pop(dropped_ev, None)
        items = [it for it in items if it.get("evidence_id") != dropped_ev]
        if dropped_tid is not None and dropped_tid in evidence_turn_ids:
            evidence_turn_ids.remove(dropped_tid)
        was_truncated = True
        final_dynamic = _compose_full(outline_header, dynamic, extra_entries)

    if outline_header and _combined_tokens(prefix, final_dynamic) > budget:
        outline_header = ""
        was_truncated = True
        final_dynamic = _compose_full(outline_header, dynamic, extra_entries)

    final_dynamic, trimmed_dyn = _hard_fit_dynamic(prefix, final_dynamic)
    was_truncated = was_truncated or trimmed_dyn
    if not final_dynamic and not items:
        evidence_map = {}
        evidence_turn_ids = []
    elif not final_dynamic and budget == 0:
        items = []
        evidence_map = {}
        evidence_turn_ids = []

    dyn_tokens = count_tokens(final_dynamic)
    final_total = _combined_tokens(prefix, final_dynamic)
    breakdown = {
        **bundle["token_breakdown"],
        "system_prefix": prefix_tokens,
        "prefix_tokens": prefix_tokens,
        "dynamic_memory": dyn_tokens,
        "total": final_total,
        "total_injected_tokens": final_total,
        "budget": budget,
        "budget_enforced": True,
        "tokenizer": tokenizer_name,
        "truncated": was_truncated,
    }
    return {
        **effective_recall,
        **bundle,
        "system_prefix": prefix,
        "dynamic_memory": final_dynamic,
        "empty_recall": not items,
        "disclosure": "full",
        "profile": spec.name,
        "scope_chain": scope_chain.as_list() if scope_chain else None,
        "items": items,
        "evidence_map": evidence_map,
        "evidence_turn_ids": evidence_turn_ids,
        "task_id": None,
        "task_status": workspace["status"] if workspace else None,
        "workspace_session_id": session_id or "default",
        "token_breakdown": breakdown,
    }
