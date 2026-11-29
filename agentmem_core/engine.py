"""Compatibility facade wrapping UnifiedMemoryEngine (6+1 Raw-First core) + TaskWorkspace."""
from __future__ import annotations

from hashlib import sha256
import json
import re
import time
from pathlib import Path
from typing import Any

from agentmem_core.assembler import assemble_context, render_prefix
from agentmem_core.chrono import occurrence as chrono_occurrence, parse_session_clock, resolve_temporal_spans
from agentmem_core.core.calc import deterministic_calculate
from agentmem_core.core.engine import UnifiedMemoryEngine
from agentmem_core.core.supersede import extract_state_slot
from agentmem_core.core.text import stem_terms
from agentmem_core.extract import extract_facts
from agentmem_core.lifecycle import allergy_slot, explicit_preference, is_taboo as lifecycle_is_taboo
from agentmem_core.retrieval.coverage import cover_evidence, facet_search_query, supported_facet
from agentmem_core.retrieval.reconstruct import bridge_keys, merge_passes, select_bridged
from agentmem_core.retrieval.rerank_budget import RerankBudget
from agentmem_core.foresight import interval as foresight_interval
from agentmem_core.gate import precision_gate
from agentmem_core.identifiers import extract_identifiers
from agentmem_core.llm import MockLLMClient
from agentmem_core.policy import travel_revision
from agentmem_core.reranker import CalibratedLocalReranker
from agentmem_core.router import CASUAL, TASK, route_query
from agentmem_core.storage.base import DEFAULT_SCOPE, RecallFilter
from agentmem_core.temporal import parse_temporal_intent, temporal_competition
from agentmem_core.textutil import estimate_tokens, normalize_entity, strip_step_tags, tokenize_for_fts
from agentmem_core.tools import MemoryTools
from agentmem_core.vector import HashedTfidfEmbedder
from agentmem_core.verification import supports_claim
from agentmem_core.versioning import extract_versions, score_version_match
from agentmem_core.working_memory import TaskWorkspace

_CLAUSE_SPLIT_RE = re.compile(r"\s*[;；\n]+\s*")
_CN_PRONOUN_RE = re.compile(r"^(?:他|她|它|这位|那位)")
_CN_SUBJECT_RE = re.compile(r"^([\u4e00-\u9fff]{2,4}?)(?:将|要|去|在|是|对|的|前往|准备|计划)")
_CONSTRAINT_HINT_RE = re.compile(r"(?:过敏|不能吃|禁止|禁忌|never|allergic|must not|do not)", re.I)
_REVOCATION_ZH_RE = re.compile(r"(?:不再对.{1,16}过敏|取消.{0,8}周会|请?忘掉.{1,20}|删除.{1,20}(?:密码|记录))")
_REVOCATION_ALLERGY_EN_RE = re.compile(r"\bno\s+longer\s+allergic\s+to\s+([A-Za-z][A-Za-z\s-]{1,24})", re.I)
_CAT_LOCATION_RE = re.compile(r"(?:海边城市|城市|景点|地方|国家|地区|去哪玩|散步)")
_PREF_QUERY_RE = re.compile(r"\b(?:prefer|recommend\w*|like|favorite|podcast|breakfast)\b|喜欢|偏好|推荐", re.I)
_TABOO_QUERY_RE = re.compile(r"\b(?:allergic|allergies|allergy|taboo|avoid|prohibit\w*)\b|过敏|禁忌|不能吃|禁止", re.I)
_PREF_CONTEXT_RE = re.compile(r"\bfor\s+([a-z]{3,18})\b", re.I)


def _fit_context(items: list[dict], top_k: int = 10, token_budget: int = 2048) -> list[dict]:
    """Fit ranked items into ``top_k`` and ``token_budget`` (shared by eval/paired.py)."""
    out: list[dict] = []
    used = 0
    for item in items[: max(0, int(top_k))]:
        txt = item.get("text") or item.get("plain") or ""
        cost = estimate_tokens(txt) + 2
        if out and used + cost > token_budget:
            break
        out.append(item)
        used += cost
    return out


def baseline_rrf(candidates: list[dict]) -> list[dict]:
    """Return candidates ordered strictly by descending ``rrf_score`` (shared by eval/paired.py)."""
    return sorted(candidates, key=lambda c: (-float(c.get("rrf_score", c.get("final_score", 0.0))), str(c.get("id", ""))))


def _version_matches_text(query_versions, text: str) -> tuple[bool, bool]:
    """Return ``(has_any_version_in_text, has_compatible_version)``."""
    mem_vers = extract_versions(text or "")
    if not mem_vers:
        return False, False
    for qv in query_versions:
        for mv in mem_vers:
            if score_version_match(qv, mv).confidence > 0:
                return True, True
    return True, False


def _filter_clauses_for_versions(text: str, query_versions) -> str:
    """When a multi-clause sentence contains multiple versions, keep only clauses matching query_versions."""
    if not query_versions:
        return text
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text or "") if c.strip()]
    if len(clauses) <= 1:
        return text
    matched = [c for c in clauses if _version_matches_text(query_versions, c)[1]]
    return "; ".join(matched) if matched else text


class CognitiveMemoryEngine(TaskWorkspace):
    """Thin backward-compatible facade delegating storage & retrieval directly to 6+1 ``UnifiedMemoryEngine``."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        db_url: str | Path | None = None,
        llm=None,
        vector=None,
        reranker=None,
        clock=None,
        enable_casual_bypass: bool = True,
        enable_timeline_buffer: bool = True,
        per_channel_k: int = 30,
        working_window: int = 12,
        allow_empty_recall: bool = True,
        cliff_ratio: float = 0.45,
        redact_secrets: bool = False,
        **_ignored,
    ):
        target = db_url if db_url is not None else db_path
        self._fixed_time: float | None = None
        self._base_clock = clock or time.time
        self.llm = llm if llm is not None else MockLLMClient()
        self.vector = vector if vector is not None else HashedTfidfEmbedder()
        self.reranker = reranker if reranker is not None else CalibratedLocalReranker()
        self.enable_casual_bypass = bool(enable_casual_bypass)
        self.enable_timeline_buffer = bool(enable_timeline_buffer)
        self.per_channel_k = int(per_channel_k)
        self.working_window = int(working_window)
        self.allow_empty_recall = bool(allow_empty_recall)
        self.cliff_ratio = float(cliff_ratio)
        self.superseded_weight = 0.35
        self.fallback_count = 0
        self.origin: tuple[float, float] = (0.0, 0.0)
        self.radius: float = 0.25
        self.pending: list[dict[str, Any]] = []
        self._consolidated_fact_cursor: dict[tuple[str, str], int] = {}
        self._consolidated_tool_cursor: dict[tuple[str, str], int] = {}

        self._unified = UnifiedMemoryEngine(
            db_url=target,
            llm=self.llm,
            vector=self.vector,
            reranker=None,
            clock=self._now,
            enable_casual_bypass=self.enable_casual_bypass,
            redact_secrets=redact_secrets,
        )
        self.store = self._unified.store
        self._timeline_events = 0

    @classmethod
    def from_unified(cls, unified: UnifiedMemoryEngine) -> "CognitiveMemoryEngine":
        """Create a thin compatibility facade sharing an existing ``UnifiedMemoryEngine`` & store."""
        inst = cls.__new__(cls)
        inst._fixed_time = None
        inst._base_clock = getattr(unified, "_clock", time.time)
        inst.llm = unified.llm
        inst.vector = unified.store.embedder
        inst.reranker = unified.reranker
        inst.enable_casual_bypass = getattr(unified, "enable_casual_bypass", True)
        inst.enable_timeline_buffer = True
        inst.per_channel_k = 30
        inst.working_window = 12
        inst.allow_empty_recall = True
        inst.cliff_ratio = 0.45
        inst.fallback_count = 0
        inst.origin = (0.0, 0.0)
        inst.radius = 0.25
        inst.pending = []
        inst._consolidated_fact_cursor = {}
        inst._consolidated_tool_cursor = {}
        inst._unified = unified
        inst.store = unified.store
        inst._timeline_events = 0
        return inst

    def _now(self) -> float:
        if self._fixed_time is not None:
            return float(self._fixed_time)
        return float(self._base_clock())

    def set_time(self, timestamp: float) -> None:
        self._fixed_time = float(timestamp)

    def reset_clock(self) -> None:
        self._fixed_time = None

    def close(self) -> None:
        self._unified.close()

    def _control_state(self, scope: tuple[str, str, str | None] = DEFAULT_SCOPE) -> tuple:
        return (self.fallback_count, self.origin, self.radius, scope)

    # ---- Session Buffer & Working Memory ----

    def buffer_turn(
        self,
        text: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        role: str = "user",
        timestamp: float | None = None,
        event_time: float | None = None,
        mention_time: float | str | None = None,
        speaker: str | None = None,
    ) -> int:
        now = self._now() if timestamp is None else float(timestamp)
        m_ts = parse_session_clock(mention_time) if isinstance(mention_time, str) else mention_time
        ev_ts = now if event_time is None else float(event_time)
        return self.store.buffer_turn(
            text,
            now,
            scope=(user_id, agent_id, session_id),
            role=role,
            event_ts=ev_ts,
            speaker=speaker,
            mention_time=m_ts if m_ts is not None else now,
        )

    def get_recent_turns(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.store.get_recent_turns(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            limit=self.working_window if limit is None else int(limit),
            include_buffered=True,
        )

    def working_memory(
        self,
        session_id: str = "default",
        *,
        user_id: str = "default",
        agent_id: str = "default",
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.get_recent_turns(user_id=user_id, agent_id=agent_id, session_id=session_id, limit=limit)

    def flush_session(
        self,
        session_id: str = "default",
        *,
        user_id: str = "default",
        agent_id: str = "default",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        rows = self.store.get_recent_turns(user_id=user_id, agent_id=agent_id, session_id=session_id, limit=1000, include_buffered=True)
        buffered = [r for r in rows if r.get("status") == "buffered"]
        if not buffered:
            return {"turn_ids": [], "operations": []}

        ops: list[dict[str, Any]] = []
        turn_ids: list[int] = []
        last_cn_subject: str | None = None
        for r in buffered:
            tid = int(r["turn_id"])
            turn_ids.append(tid)
            raw_text = str(r["text"] or "").strip()
            ts = float(r.get("mention_time") or r.get("event_ts") or (self._now() if timestamp is None else timestamp))

            # Resolve single unambiguous CN subject antecedent when flushed offline
            m_subj = _CN_SUBJECT_RE.match(raw_text)
            if m_subj:
                last_cn_subject = m_subj.group(1)
            resolved_text = raw_text
            if last_cn_subject and _CN_PRONOUN_RE.match(resolved_text):
                resolved_text = _CN_PRONOUN_RE.sub(last_cn_subject, resolved_text, count=1)

            # Resolve relative dates (e.g. "yesterday") into explicit ISO dates + event_time_start
            ev_ts = float(r.get("event_ts") or ts)
            spans = resolve_temporal_spans(resolved_text, ts)
            if spans:
                ev_ts = float(spans[0].start)
                iso = time.strftime("%Y-%m-%d", time.gmtime(ev_ts))
                if iso not in resolved_text:
                    resolved_text = f"{resolved_text} ({iso})"

            fid = self.remember(
                resolved_text,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                source_turn_ids=[tid],
                timestamp=ts,
                event_time_start=ev_ts,
                is_constraint=bool(_CONSTRAINT_HINT_RE.search(resolved_text)),
            )
            ops.append({"action": "ADD", "line_id": fid, "turn_id": tid})
        self.store.commit_buffered_turns(turn_ids, scope=(user_id, agent_id, session_id))
        return {"turn_ids": turn_ids, "operations": ops}

    def drain(self, *, user_id: str | None = None, agent_id: str | None = None) -> list[dict[str, Any]]:
        remaining: list[dict[str, Any]] = []
        to_run: list[dict[str, Any]] = []
        for item in self.pending:
            if (user_id is None or item.get("user_id") == user_id) and (agent_id is None or item.get("agent_id") == agent_id):
                to_run.append(item)
            else:
                remaining.append(item)
        self.pending = remaining
        out: list[dict[str, Any]] = []
        for item in to_run:
            kw = {k: v for k, v in item.items() if k != "scope"}
            out.append(self.add(**kw, sync=True))
        return out

    # ---- Write API: add / retain / remember / record_tool_call ----

    def add(
        self,
        text: str | None = None,
        *,
        buffered_turn_id: int | None = None,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        role: str = "user",
        timestamp: float | None = None,
        event_time: float | None = None,
        mention_time: float | str | None = None,
        speaker: str | None = None,
        trigger: str = "turn",
        ttl_seconds: float | None = None,
        expires_at: float | None = None,
        valid_from: float | None = None,
        sync: bool = True,
        **_ignored,
    ) -> dict[str, Any]:
        now = self._now() if timestamp is None else float(timestamp)
        if not sync:
            if not text or not str(text).strip():
                raise ValueError("nonempty text is required")
            tid = self.buffer_turn(
                text,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                role=role,
                timestamp=now,
                event_time=event_time,
                mention_time=mention_time,
                speaker=speaker,
            )
            self.pending.append({
                "scope": (user_id, agent_id, session_id),
                "text": text,
                "buffered_turn_id": tid,
                "user_id": user_id,
                "agent_id": agent_id,
                "session_id": session_id,
                "role": role,
                "timestamp": now,
                "event_time": event_time,
                "mention_time": mention_time,
                "speaker": speaker,
                "trigger": trigger,
                "ttl_seconds": ttl_seconds,
                "expires_at": expires_at,
                "valid_from": valid_from,
            })
            return {"turn_id": tid, "operations": [], "queued": True}
        m_ts = parse_session_clock(mention_time) if isinstance(mention_time, str) else mention_time
        eff_mention = float(m_ts) if m_ts is not None else now
        self._timeline_events += 1

        if buffered_turn_id is not None:
            trows = self.store.raw_turns_by_ids([int(buffered_turn_id)], user_id=user_id, agent_id=agent_id, session_id=session_id)
            if not trows:
                raise ValueError("buffered turn not found in scope")
            trow = trows[0]
            if trow.get("status") != "buffered":
                return {"turn_id": int(buffered_turn_id), "operations": [], "deduplicated": True}
            content = str(text if text is not None else trow["text"])
            fid = self.remember(
                content,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                source_turn_ids=[int(buffered_turn_id)],
                timestamp=float(trow.get("event_ts") or now),
                is_constraint=bool(_CONSTRAINT_HINT_RE.search(content)),
            )
            self.store.commit_buffered_turns([int(buffered_turn_id)], scope=(user_id, agent_id, session_id))
            return {"turn_id": int(buffered_turn_id), "operations": [{"action": "ADD", "line_id": fid}]}

        if not text or not str(text).strip():
            raise ValueError("nonempty text is required")

        if trigger == "session_end":
            tid = self.buffer_turn(
                text,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                role=role,
                timestamp=now,
                event_time=event_time,
                mention_time=m_ts,
                speaker=speaker,
            )
            return {"turn_id": tid, "operations": [], "buffered": True}

        # Exact-normalized hash dedup against existing active rules in scope
        norm_key = " ".join(strip_step_tags(text).casefold().split())
        norm_hash = sha256(norm_key.encode("utf-8")).hexdigest()[:20]
        if role == "assistant" and ttl_seconds is None and expires_at is None:
            v_from, v_exp = valid_from, None
        else:
            v_from, v_exp = foresight_interval(text, now, ttl_seconds=ttl_seconds, expires_at=expires_at, valid_from=valid_from)

        # Check if exact same normalized rule already exists in scope
        existing_rules = self.store.snapshot(scope=(user_id, agent_id, session_id), include_superseded=False, include_cold=True)
        matched_rule = None
        for r in existing_rules:
            r_norm = " ".join(strip_step_tags(r.get("plain") or "").casefold().split())
            if sha256(r_norm.encode("utf-8")).hexdigest()[:20] == norm_hash:
                matched_rule = r
                break

        res = self._unified.ingest_turn(
            text,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            role=role,
            timestamp=now,
            event_time=event_time,
            mention_time=m_ts if m_ts is not None else now,
            speaker=speaker,
            expires_at=v_exp,
            valid_from=v_from,
            redact_secrets=False,
        )
        tid = int(res["turn_id"])

        if matched_rule is not None:
            # Always preserve immutable raw log turn on exact-normalized hash dedup
            if res.get("deduplicated"):
                with self.store.transaction():
                    tid = self.store.append_raw_turn(
                        text,
                        now,
                        event_ts=event_time if event_time is not None else now,
                        scope=(user_id, agent_id, session_id),
                        role=role,
                        speaker=speaker,
                        mention_time=eff_mention,
                        scope_key=f"user:{user_id}",
                        status="active",
                    )
            fid = matched_rule["id"]
            src_turns = list(matched_rule.get("source_turn_ids") or ())
            if tid not in src_turns:
                src_turns.append(tid)
            with self.store.transaction():
                self.store.conn.execute(
                    "UPDATE memory_rules SET source_turn_ids=?, version=version+1, mention_count=mention_count+1, updated_at=? WHERE id=?",
                    (json.dumps(src_turns), now, fid),
                )
            return {
                "turn_id": tid,
                "operations": [{"action": "NOOP", "line_id": fid, "dedup_level": "hash"}],
                "deduplicated": True,
            }

        # Handle explicit Chinese soft-delete revocations (e.g. "老周不再对花粉过敏。" / "取消本周周会。" / "请忘掉苏晚的门禁密码。")
        if _REVOCATION_ZH_RE.search(text):
            rev_toks = {t for t in tokenize_for_fts(text).split() if len(t) >= 2 and t not in {"不再", "取消", "本周", "请忘", "忘掉"}}
            active_in_scope = self.store.snapshot(scope=(user_id, agent_id, session_id), include_superseded=False, include_cold=False)
            deleted_ops: list[dict[str, Any]] = []
            for row in active_in_scope:
                row_toks = {t for t in tokenize_for_fts(row.get("plain") or "").split() if len(t) >= 2}
                if len(rev_toks & row_toks) >= 2 or ({"周会"} <= (rev_toks & row_toks)):
                    if self.store.delete_fact(row["id"], hard=False, scope=(user_id, agent_id, session_id), timestamp=now):
                        deleted_ops.append({"action": "DELETE_LINE", "line_id": row["id"]})
            if deleted_ops:
                # Also mark matching raw_turns inactive so raw_turns search won't resurrect the revoked fact
                for op in deleted_ops:
                    r_del = self.store.get_line(op["line_id"], scope=(user_id, agent_id, session_id), include_deleted=True)
                    if r_del:
                        for stid in r_del.get("source_turn_ids") or ():
                            with self.store.transaction():
                                self.store.conn.execute("UPDATE raw_turns SET status='deleted' WHERE turn_id=?", (int(stid),))
                                self.store.delete_fts(f"turn:{int(stid)}")
                with self.store.transaction():
                    self.store.conn.execute("UPDATE raw_turns SET status='deleted' WHERE turn_id=?", (tid,))
                    self.store.delete_fts(f"turn:{tid}")
                self._refresh_core_snapshot(user_id=user_id, agent_id=agent_id, now=now)
                return {"turn_id": tid, "operations": deleted_ops, "facts": []}

        # Also materialize a lightweight rule record for callers inspecting store.snapshot() / get_line(line_id)
        # while propagating any slot-level supersedes strictly within (user_id, agent_id, session_id)!
        is_c = bool(_CONSTRAINT_HINT_RE.search(text)) and not text.strip().endswith(("?", "？")) and role != "assistant"
        is_neg_allergy = bool(_REVOCATION_ALLERGY_EN_RE.search(text))
        is_taboo_val = bool(role != "assistant" and not text.strip().endswith(("?", "？")) and not is_neg_allergy and not re.search(r"\bnot\s+allergic\b", text, re.I) and lifecycle_is_taboo(text))
        if is_neg_allergy or re.search(r"\bnot\s+allergic\b", text, re.I) or (not is_taboo_val and "cannot open" in text.casefold()):
            is_c = False
        pref_obj = explicit_preference(text, speaker) if role != "assistant" else None
        slot = extract_state_slot(text, speaker=speaker)
        slot_key = slot.slot_key if slot is not None else ""
        cross_session_slot = False
        # Personal runtime version upgrade slot takes priority over generic 'switch' regex (e.g. "I use Python v3.11.2" -> "I upgraded to Python v3.11.4")
        vers = extract_versions(text)
        if vers and vers[0].product_family and re.search(r"\b(?:use|using|upgraded|switched|moved|migrated|running)\b", text, re.I):
            subj_v = (speaker or "user").strip().split()[0].casefold()
            slot_key = f"{subj_v}:runtime_version:{vers[0].product_family}"
            cross_session_slot = True
        elif not slot_key and pref_obj is not None:
            m_ctx = _PREF_CONTEXT_RE.search(text)
            if m_ctx:
                subj_p = (speaker or "user").strip().casefold()
                slot_key = f"{subj_p}:pref:{m_ctx.group(1).casefold()}"
                cross_session_slot = True
        elif slot is not None and slot.slot_key.endswith(":residence"):
            cross_session_slot = True
        ev_ts_val = float(event_time if event_time is not None else eff_mention)
        rule_text = text
        if event_time is None and re.search(r"\b(?:yesterday|last\s+week|last\s+month|\d+\s+days?\s+ago)\b|昨天|前天|上周|上个月", text, re.I):
            rel_spans = resolve_temporal_spans(text, eff_mention)
            if rel_spans and rel_spans[0].start is not None:
                ev_ts_val = float(rel_spans[0].start)
                iso_rel = time.strftime("%Y-%m-%d", time.gmtime(ev_ts_val))
                if iso_rel not in rule_text:
                    rule_text = f"{rule_text} ({iso_rel})"
        is_temporary = v_exp is not None
        auto_zkeys: list[str] = []
        for ef in extract_facts(text):
            for zk in ef.get("zkeys") or ():
                if zk not in auto_zkeys:
                    auto_zkeys.append(zk)
        if speaker and speaker.strip().casefold() not in {"user", "assistant", "system"}:
            sk = f"人物:{speaker.strip()}"
            if sk not in auto_zkeys:
                auto_zkeys.append(sk)

        # Find prior active rule(s) in this session superseded by the same slot_key or raw_turn supersede
        # Temporary overrides (e.g. "拔牙后一周内禁饮咖啡") NEVER supersede permanent rules!
        sup_tids: list[int] = []
        old_fids: list[str] = []
        if is_neg_allergy:
            m_al = _REVOCATION_ALLERGY_EN_RE.search(text)
            allergen = m_al.group(1).strip().rstrip(".,!?").casefold() if m_al else ""
            if allergen:
                for row in self.store.snapshot(scope=(user_id, agent_id, None), include_superseded=False, include_cold=False):
                    p_low = (row.get("plain") or "").casefold()
                    if "allergic" in p_low and allergen in p_low and "no longer" not in p_low and "not allergic" not in p_low:
                        old_fids.append(row["id"])
        elif not is_temporary:
            for raw_sid in (*(res.get("superseded_turn_ids") or ()), *(res.get("superseded_fact_ids") or ())):
                s = str(raw_sid)
                if s.startswith("turn:") and s.split(":", 1)[1].isdigit():
                    sup_tids.append(int(s.split(":", 1)[1]))
                elif s.isdigit():
                    sup_tids.append(int(s))
            sup_tids = list(dict.fromkeys(sup_tids))

            if slot_key:
                if cross_session_slot:
                    srows = self.store.conn.execute(
                        """SELECT id, root_fact_id, version, event_time_start FROM memory_rules
                           WHERE user_id=? AND agent_id=? AND override_key=? AND status='active' AND expires_at IS NULL
                           ORDER BY event_time_start ASC, version ASC, created_at ASC""",
                        (user_id, agent_id, slot_key),
                    ).fetchall()
                else:
                    srows = self.store.conn.execute(
                        """SELECT id, root_fact_id, version, event_time_start FROM memory_rules
                           WHERE user_id=? AND agent_id=? AND session_id=? AND override_key=? AND status='active' AND expires_at IS NULL
                           ORDER BY event_time_start ASC, version ASC, created_at ASC""",
                        (user_id, agent_id, session_id, slot_key),
                    ).fetchall()
                old_fids.extend(str(r["id"]) for r in srows if float(r["event_time_start"] or 0.0) <= ev_ts_val)
            if sup_tids:
                sup_map = self.store.facts_for_turn_ids(sup_tids, user_id=user_id, agent_id=agent_id, session_id=None if cross_session_slot else session_id, include_superseded=False)
                for ids in sup_map.values():
                    for ofid in ids:
                        if ofid not in old_fids:
                            old_fids.append(ofid)

        prev_fid = old_fids[-1] if old_fids else None
        prev_row = self.store.get_line(prev_fid, scope=(user_id, agent_id, None if (is_neg_allergy or cross_session_slot) else session_id)) if prev_fid else None
        prev_root = (prev_row.get("root_fact_id") or prev_fid) if prev_row else None
        prev_ver = int(prev_row.get("version") or 1) if prev_row else 0

        fid = self.remember(
            rule_text,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            source_turn_ids=[tid],
            timestamp=eff_mention,
            mention_time=eff_mention,
            speaker=speaker,
            event_time_start=ev_ts_val,
            is_constraint=is_c,
            salience_tag="taboo" if is_taboo_val else "core_rule",
            valid_from=v_from,
            expires_at=v_exp,
            override_key="" if is_temporary else slot_key,
            root_fact_id=prev_root,
            supersedes_id=prev_fid,
            version=prev_ver + 1 if prev_fid else 1,
            zkeys=auto_zkeys,
        )
        old_fids = [ofid for ofid in old_fids if ofid != fid]
        if old_fids:
            with self.store.transaction():
                for ofid in old_fids:
                    orow_old = self.store.conn.execute(
                        "SELECT source_turn_ids FROM memory_rules WHERE id=?", (ofid,)
                    ).fetchone()
                    self.store.conn.execute(
                        "UPDATE memory_rules SET status='superseded', superseded_by=?, valid_until=?, updated_at=? WHERE id=?",
                        (fid, ev_ts_val, now, ofid),
                    )
                    if orow_old:
                        try:
                            old_stids = json.loads(orow_old["source_turn_ids"] or "[]")
                        except Exception:
                            old_stids = []
                        for ost in old_stids:
                            self.store.conn.execute(
                                "UPDATE raw_turns SET status='superseded', superseded_by=? WHERE turn_id=? AND status='active'",
                                (tid, int(ost)),
                            )
                # Cascade staleness onto any active observation derived from superseded facts
                obs_rows = self.store.conn.execute(
                    "SELECT id, derived_from_ids FROM memory_rules WHERE user_id=? AND agent_id=? AND status='active' AND memory_type='observation'",
                    (user_id, agent_id),
                ).fetchall()
                old_set = set(old_fids)
                for orow in obs_rows:
                    try:
                        dids = set(json.loads(orow["derived_from_ids"] or "[]"))
                    except Exception:
                        dids = set()
                    if old_set & dids:
                        self.store.conn.execute(
                            "UPDATE memory_rules SET is_stale=1, staleness_status='stale', stale_reason='source_superseded', updated_at=? WHERE id=?",
                            (now, orow["id"]),
                        )
            if is_neg_allergy:
                # Strip superseded allergy text from core_profile while preserving procedural_rules
                snap = self.store.get_core_snapshot(user_id=user_id, agent_id=agent_id)
                sup_plains = {(self.store.get_line(ofid, scope=(user_id, agent_id, None), include_deleted=True) or {}).get("plain", "") for ofid in old_fids}
                kept_lines = [ln for ln in (snap.get("core_profile") or "").splitlines() if ln.strip() and not any(sp and (ln.strip() in sp or sp in ln.strip()) for sp in sup_plains)]
                self.store.set_core_snapshot("\n".join(kept_lines), snap.get("procedural_rules") or [], user_id=user_id, agent_id=agent_id, updated_at=now)
        action_name = "TEMPORARY_OVERRIDE" if is_temporary else "ADD"
        return {
            "turn_id": tid,
            "operations": [{"action": action_name, "line_id": fid}],
            "facts": [self.store.get_line(fid, scope=(user_id, agent_id, session_id))],
            "superseded_turn_ids": sup_tids,
        }

    retain = add

    def remember(
        self,
        text: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        source_turn_ids: list[int] | tuple[int, ...] = (),
        derived_from_ids: list[str] | tuple[str, ...] = (),
        tool_call_id: str | None = None,
        tool_call_ids: list[str] | tuple[str, ...] = (),
        memory_type: str = "fact",
        epistemic_scope: str | None = None,
        trigger: str = "",
        confidence: float = 1.0,
        is_constraint: bool = False,
        zkeys: list[str] | tuple[str, ...] = (),
        timestamp: float | None = None,
        event_time_start: float | None = None,
        mention_time: float | str | None = None,
        speaker: str | None = None,
        ttl_seconds: float | None = None,
        expires_at: float | None = None,
        valid_from: float | None = None,
        override_key: str = "",
        salience_tag: str = "core_rule",
        root_fact_id: str | None = None,
        supersedes_id: str | None = None,
        version: int = 1,
        **_ignored,
    ) -> str:
        if not text or not str(text).strip():
            raise ValueError("nonempty text is required")
        if not source_turn_ids and not tool_call_id and not tool_call_ids and not _ignored.get("_internal"):
            raise ValueError("remember requires real source_turn_ids or tool_call_id provenance")
        if tool_call_id is not None:
            if not self.store.tool_calls((user_id, agent_id, None), call_id=tool_call_id):
                raise ValueError(f"registered tool_call_id not found: {tool_call_id!r}")
        now = self._now() if timestamp is None else float(timestamp)
        m_ts = parse_session_clock(mention_time) if isinstance(mention_time, str) else mention_time
        eff_mention = float(m_ts) if m_ts is not None else now
        ev_ts = eff_mention if event_time_start is None else float(event_time_start)
        v_from, v_exp = foresight_interval(text, now, ttl_seconds=ttl_seconds, expires_at=expires_at, valid_from=valid_from)
        eff_epistemic = epistemic_scope or ("procedural" if memory_type == "procedural" else "world")
        tc_ids = list(dict.fromkeys([*(tool_call_ids or ()), *([tool_call_id] if tool_call_id else [])]))
        spans = resolve_temporal_spans(text, eff_mention)
        occ_span = chrono_occurrence(text, spans)
        occ_start = float(occ_span.start) if (occ_span and occ_span.start is not None) else None
        occ_end = float(occ_span.end) if (occ_span and occ_span.end is not None) else None
        plain_str = f"{speaker}: {text.strip()}" if (speaker and speaker not in text) else text.strip()
        # Smooth opinion confidence updates idempotently when the same opinion is reinforced
        if eff_epistemic == "opinion":
            norm_plain = " ".join(strip_step_tags(plain_str).casefold().split())
            existing_ops = self.store.conn.execute(
                """SELECT id, plain, confidence, source_turn_ids FROM memory_rules
                   WHERE user_id=? AND agent_id=? AND session_id=? AND epistemic_scope='opinion' AND status='active'""",
                (user_id, agent_id, session_id),
            ).fetchall()
            for erow in existing_ops:
                if " ".join(strip_step_tags(erow["plain"] or "").casefold().split()) == norm_plain:
                    old_conf = float(erow["confidence"] or 0.5)
                    smoothed = round(0.75 * old_conf + 0.25 * float(confidence), 6)
                    try:
                        prev_tids = json.loads(erow["source_turn_ids"] or "[]")
                    except Exception:
                        prev_tids = []
                    merged_tids = list(dict.fromkeys([*prev_tids, *(int(t) for t in (source_turn_ids or ()))]))
                    with self.store.transaction():
                        self.store.conn.execute(
                            "UPDATE memory_rules SET confidence=?, source_turn_ids=?, updated_at=? WHERE id=?",
                            (smoothed, json.dumps(merged_tids), now, erow["id"]),
                        )
                    return str(erow["id"])
        with self.store.transaction():
            rec = self.store.insert_rule(
                plain=plain_str,
                title=plain_str[:64],
                kind="rule" if memory_type == "procedural" else "world",
                memory_type=memory_type,
                epistemic_scope=eff_epistemic,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                scope_key=f"user:{user_id}",
                override_key=override_key,
                trigger_text=trigger,
                confidence=confidence,
                salience_tag=salience_tag,
                version=version,
                is_constraint=bool(is_constraint),
                ingest_time=eff_mention,
                event_time_start=ev_ts,
                occurrence_start=occ_start,
                occurrence_end=occ_end,
                source_turn_ids=[int(t) for t in (source_turn_ids or ())],
                derived_from_ids=list(derived_from_ids or ()),
                tool_call_ids=tc_ids,
                root_fact_id=root_fact_id,
                supersedes_id=supersedes_id,
                valid_from=v_from,
                expires_at=v_exp,
                zkeys=zkeys,
            )
        fid = rec["id"] if isinstance(rec, dict) else str(rec)
        return fid

    def record_tool_call(
        self,
        tool_call_id: str,
        *,
        trigger: str = "",
        technique: str = "",
        success: bool = True,
        source_turn_ids: list[int] | tuple[int, ...] = (),
        derived_from_ids: list[str] | tuple[str, ...] = (),
        task_id: str | None = None,
        evidence: str | None = None,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        timestamp: float | None = None,
    ) -> str:
        now = self._now() if timestamp is None else float(timestamp)
        self.store.record_tool_call(
            (user_id, agent_id, session_id),
            tool_call_id=tool_call_id,
            trigger_text=trigger,
            technique=technique,
            success=success,
            source_turn_ids=source_turn_ids,
            derived_from_ids=derived_from_ids,
            created_at=now,
            task_id=task_id,
        )
        if task_id is not None and evidence:
            return self.record_task_evidence(
                task_id,
                evidence,
                "tool_evidence",
                [f"tool_call:{tool_call_id}"],
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
            )
        return tool_call_id

    # ---- Consolidation, Forgetting & Lifecycle ----

    def forget(
        self,
        fact_id: str | None = None,
        *,
        query: str | None = None,
        hard: bool = False,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        timestamp: float | None = None,
        **_ignored,
    ) -> bool:
        now = self._now() if timestamp is None else float(timestamp)
        target_id = fact_id
        if target_id is None and query:
            hits = self.store.search_lexical(query, user_id=user_id, agent_id=agent_id, session_id=session_id, top_n=1)
            if not hits:
                return False
            target_id = hits[0]["id"]
        if not target_id:
            return False
        ok = self.store.delete_fact(target_id, hard=hard, scope=(user_id, agent_id, session_id), timestamp=now)
        if not ok and session_id is None:
            ok = self._unified.forget(target_id, hard=hard, user_id=user_id, agent_id=agent_id)
        if ok:
            # Refresh core profile snapshot so forgotten procedural rules disappear from system_prefix
            self._refresh_core_snapshot(user_id=user_id, agent_id=agent_id, now=now)
        return ok

    delete = forget

    def _refresh_core_snapshot(self, *, user_id: str, agent_id: str, now: float) -> dict[str, Any]:
        active = self.store.snapshot(scope=(user_id, agent_id, None), include_superseded=False, include_cold=False, include_derived=True)
        constraints = [r["plain"] for r in active if r.get("is_constraint") and r.get("memory_type") != "procedural"]
        procs = [r["plain"] for r in active if r.get("memory_type") == "procedural"]
        profile_text = "\n".join(constraints[:12])
        return self.store.set_core_snapshot(profile_text, procs[:12], user_id=user_id, agent_id=agent_id, updated_at=now)

    def consolidate(
        self,
        *,
        min_new_facts: int = 8,
        force: bool = False,
        user_id: str = "default",
        agent_id: str = "default",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        now = self._now() if timestamp is None else float(timestamp)
        owner = (user_id, agent_id)
        all_facts = self.store.snapshot(scope=(user_id, agent_id, None), include_superseded=False, include_cold=False, include_derived=False)
        last_cnt = self._consolidated_fact_cursor.get(owner, 0)
        new_facts = max(0, len(all_facts) - last_cnt)

        calls = self.store.tool_calls((user_id, agent_id, None), after_seq=self._consolidated_tool_cursor.get(owner, 0))
        if not force and new_facts < int(min_new_facts) and not calls:
            snap = self.store.get_core_snapshot(user_id=user_id, agent_id=agent_id)
            return {"skipped": True, "new_facts": new_facts, "observation_ids": [], "procedural_ids": [], "prefix_version": snap["prefix_version"]}

        obs_ids: list[str] = []
        stale_obs = [o for o in self.store.list_observations(user_id=user_id, agent_id=agent_id, include_stale=True) if o.get("is_stale")]
        if stale_obs and all_facts:
            dids = [f["id"] for f in all_facts]
            stids = list(dict.fromkeys(t for f in all_facts for t in (f.get("source_turn_ids") or ())))
            summary = " | ".join(strip_step_tags(f["plain"])[:80] for f in all_facts[:4])
            for old_o in stale_obs:
                new_oid = self.store.supersede_fact(
                    old_o["id"],
                    plain=f"Consolidated observation: {summary}",
                    kind="belief",
                    memory_type="observation",
                    epistemic_scope="observation",
                    ingest_time=now,
                    event_time_start=now,
                    scope=(user_id, agent_id, None),
                )
                if new_oid:
                    with self.store.transaction():
                        self.store.conn.execute(
                            "UPDATE memory_rules SET derived_from_ids=?, source_turn_ids=?, is_stale=0, staleness_status='fresh' WHERE id=?",
                            (json.dumps(dids), json.dumps(stids), new_oid),
                        )
                    obs_ids.append(new_oid)
        elif (len(all_facts) >= 2 or (force and len(all_facts) >= 1)) and (new_facts > 0 or force):
            batch = all_facts[last_cnt:] if len(all_facts) - last_cnt >= 2 else all_facts[-4:]
            dids = [f["id"] for f in batch]
            existing_obs = self.store.list_observations(user_id=user_id, agent_id=agent_id, include_stale=False)
            if not any(list(o.get("derived_from_ids") or ()) == dids for o in existing_obs):
                stids = list(dict.fromkeys(t for f in batch for t in (f.get("source_turn_ids") or ())))
                summary = " | ".join(strip_step_tags(f["plain"])[:80] for f in batch[:4])
                oid = self.store.insert_observation(
                    f"Consolidated observation: {summary}",
                    derived_from_ids=dids,
                    source_turn_ids=stids,
                    user_id=user_id,
                    agent_id=agent_id,
                    timestamp=now,
                )
                obs_ids.append(oid)

        proc_ids: list[str] = []
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for c in calls:
            if c.get("success"):
                grouped.setdefault((c.get("trigger_text", ""), c.get("technique", "")), []).append(c)
        for (trig, tech), items in grouped.items():
            if len(items) >= 2 and tech:
                stids = list(dict.fromkeys(t for it in items for t in (it.get("source_turn_ids") or ())))
                dids = list(dict.fromkeys(f for it in items for f in (it.get("derived_from_ids") or ())))
                tcids = [it["tool_call_id"] for it in items]
                plain = f"When {trig}: {tech}" if trig else tech
                pid = self.remember(
                    plain,
                    user_id=user_id,
                    agent_id=agent_id,
                    source_turn_ids=stids,
                    derived_from_ids=dids,
                    tool_call_ids=tcids,
                    memory_type="procedural",
                    epistemic_scope="procedural",
                    trigger=trig,
                    timestamp=now,
                )
                with self.store.transaction():
                    self.store.conn.execute("UPDATE memory_rules SET success_count=? WHERE id=?", (len(items), pid))
                proc_ids.append(pid)

        self._consolidated_fact_cursor[owner] = len(all_facts)
        if calls:
            self._consolidated_tool_cursor[owner] = max(int(c["seq"]) for c in calls)

        snap = self._refresh_core_snapshot(user_id=user_id, agent_id=agent_id, now=now)
        return {
            "skipped": False,
            "new_facts": new_facts,
            "observation_ids": obs_ids,
            "procedural_ids": proc_ids,
            "prefix_version": snap["prefix_version"],
        }

    def decay_and_archive(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        now: float | None = None,
        timestamp: float | None = None,
        half_life_days: float = 30.0,
        inactive_days: float = 90.0,
        cold_inactive_days: float | None = None,
        superseded_days: float = 30.0,
    ) -> dict[str, list[str]]:
        eff_now = timestamp if timestamp is not None else now
        eff_inactive = float(cold_inactive_days) if cold_inactive_days is not None else float(inactive_days)
        archived = self.store.archive_cold(
            (user_id, agent_id, None),
            now=self._now() if eff_now is None else float(eff_now),
            half_life_days=half_life_days,
            inactive_days=eff_inactive,
            superseded_days=superseded_days,
        )
        return {"archived_ids": archived}

    def maintain(
        self,
        *,
        force: bool = False,
        min_new_facts: int = 8,
        archive: bool = True,
        user_id: str = "default",
        agent_id: str = "default",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        c = self.consolidate(min_new_facts=min_new_facts, force=force, user_id=user_id, agent_id=agent_id, timestamp=timestamp)
        archived = self.decay_and_archive(user_id=user_id, agent_id=agent_id, now=timestamp)["archived_ids"] if archive else []
        return {**c, "consolidation": c, "archived_ids": archived}

    # ---- Recall, Context Assembly, Answer & Reflect ----

    def _hydrate_tool_call_ids(self, row: dict[str, Any]) -> dict[str, Any]:
        fid = str(row.get("id") or "")
        if fid and not fid.startswith("turn:"):
            tc = self.store.get_runtime_state("rule_tool_calls", fid, user_id=row.get("user_id", "default"), agent_id=row.get("agent_id", "default"), scope_key="user")
            if tc and tc.get("tool_call_ids"):
                row["tool_call_ids"] = list(tc["tool_call_ids"])
        return row

    def _recall(self, query: str, *legacy_args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        kwargs.pop("plan", None)
        if len(legacy_args) >= 3 and isinstance(legacy_args[2], tuple) and len(legacy_args[2]) == 3:
            kwargs.setdefault("user_id", legacy_args[2][0])
            kwargs.setdefault("agent_id", legacy_args[2][1])
            kwargs.setdefault("session_id", legacy_args[2][2])
        res = self._unified.recall(query, **kwargs)
        self._last_unified_recall = res
        ranked = [dict(r) for r in (res.get("ranked") or ())]
        uid = kwargs.get("user_id", "default")
        aid = kwargs.get("agent_id", "default")
        flt = kwargs.get("filters")
        wants_raw = bool(flt is not None and flt.memory_types and "raw_turn" in flt.memory_types)
        if not wants_raw and self.store.has_structured_facts(user_id=uid, agent_id=aid):
            ranked = [r for r in ranked if not str(r.get("id", "")).startswith("turn:")]
        preserve_plain = kwargs.get("packing_mode") in (None, "top_k")
        for idx, r in enumerate(ranked):
            r["rrf_score"] = round(1.0 / (60.0 + idx + 1.0), 6)
            r.setdefault("rrf_norm", round(max(0.0, 1.0 - idx * 0.05), 4))
            r.setdefault("exact_hit_ratio", 1.0 if r.get("exact_ident_hit") else 0.0)
            r.setdefault("version_mismatch", False)
            r.setdefault("entity_anchor", False)
            r.setdefault("status_weight", 1.0)
            r.setdefault("ce_score", float(r.get("final_score", r["rrf_norm"])))
            r.setdefault("final_score", float(r["ce_score"]))
            if preserve_plain and r.get("plain"):
                r["text"] = r["plain"]
            else:
                r.setdefault("text", r.get("plain") or "")
        return ranked

    def _coerce_ts(self, value: float | str | None, fallback: float | None = None) -> float:
        if value is None:
            return float(fallback if fallback is not None else self._now())
        if isinstance(value, str):
            parsed = parse_session_clock(value)
            if parsed is not None:
                return float(parsed)
        return float(value)

    def retrieve(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        timestamp: float | str | None = None,
        reference_time: float | str | None = None,
        mode: str = "single_query",
        top_k: int | None = None,
        token_budget: int | None = 2048,
        packing_mode: str | None = None,
        include_cold: bool = False,
        filters: RecallFilter | None = None,
        scopes: list[str] | tuple[str, ...] | None = None,
        include_raw_turns: bool = False,
        flush_pending: bool = True,
        read_only: bool = True,
        mutate_stats: bool = False,
        _trace: list[dict[str, Any]] | None = None,
        **_ignored,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        eff_budget = 2048 if token_budget is None else int(token_budget)
        if flush_pending and self.pending:
            self.drain(user_id=user_id, agent_id=agent_id)
        now = self._coerce_ts(reference_time if reference_time is not None else timestamp)
        ti = parse_temporal_intent(query, now)
        q_spans = resolve_temporal_spans(query, now)
        win_lo, win_hi = ti.start_ts, ti.end_ts
        if q_spans:
            sp_lo = float(q_spans[0].start) if q_spans[0].start is not None else None
            sp_hi = float(q_spans[0].end) if q_spans[0].end is not None else None
            if sp_lo is not None and sp_hi is not None:
                if win_lo is None or win_hi is None or (sp_hi - sp_lo) < (float(win_hi) - float(win_lo)):
                    win_lo, win_hi = sp_lo, sp_hi
            elif win_lo is None and win_hi is None:
                win_lo, win_hi = sp_lo, sp_hi
        temporal_meta = {
            "is_historical": bool(ti.is_historical),
            "rev_index": ti.rev_index,
            "order_hint": ti.order_hint,
            "start_ts": ti.start_ts,
            "end_ts": ti.end_ts,
        }
        base_f = filters if filters is not None else RecallFilter()
        eff_scopes = tuple(scopes) if scopes is not None else base_f.scopes
        if ti.is_historical and (win_lo is not None or win_hi is not None) and filters is None:
            eff_as_of = None
            eff_hist_win = (win_lo, win_hi)
        else:
            eff_as_of = now if base_f.as_of is None else base_f.as_of
            eff_hist_win = base_f.historical_window
        eff_filters = RecallFilter(
            memory_types=base_f.memory_types,
            time_start=base_f.time_start,
            time_end=base_f.time_end,
            session_provenance=base_f.session_provenance,
            scopes=eff_scopes,
            as_of=eff_as_of,
            historical_window=eff_hist_win,
        )
        eff_include_cold = bool(include_cold or (ti.is_historical and (ti.start_ts is not None or ti.end_ts is not None)))

        has_tech_lit = bool(extract_identifiers(query) or extract_versions(query))
        if self.enable_casual_bypass and not has_tech_lit and not include_cold and filters is None and scopes is None:
            if route_query(query, ()) == CASUAL:
                known_ents = self.store.entity_keys(user_id=user_id, agent_id=agent_id, query=query)
                if route_query(query, known_ents) == CASUAL:
                    cats = ["类目:地点"] if _CAT_LOCATION_RE.search(query) else []
                    return {
                        "route": CASUAL,
                        "ranked": [],
                        "hits": [],
                        "inner": [],
                        "outer": [],
                        "outer_triggered_count": 0,
                        "parsed_query": {"query": query, "query_type": "CASUAL", "entities": [], "categories": cats},
                        "reconstructed": False,
                        "bridge_entities": [],
                        "empty_retrieval": True,
                        "empty_recall": True,
                        "gate_stats": {"candidate_count": 0, "empty_reason": "casual_bypass"},
                        "matched_entities": [],
                        "scope": {"user_id": user_id, "agent_id": agent_id, "session_id": session_id},
                        "epistemic_scopes": eff_scopes,
                        "validity_as_of": eff_as_of,
                        "context": "",
                        "retrieval_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "query": query,
                    }

        self._last_unified_recall = {}
        first_top_k = self.per_channel_k if (top_k is None and self.per_channel_k < 10) else top_k
        ranked = self._recall(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            mode=mode,
            reference_time=now,
            top_k=first_top_k,
            token_budget=eff_budget,
            packing_mode=packing_mode or "top_k",
            include_cold=eff_include_cold,
            filters=eff_filters,
        )
        res = dict(self._last_unified_recall or {})
        q_stems = stem_terms(query)
        q_vers = extract_versions(query)
        gate_stats = dict(res.get("gate_stats") or {})

        # Helper to enrich candidate fields consistently across passes
        def _enrich_candidates(items: list[dict[str, Any]]) -> None:
            for r in items:
                occ = r.get("occurrence_start")
                if occ is None:
                    plain_s = r.get("plain") or r.get("text") or ""
                    ref_m = r.get("mention_time") or r.get("event_time_start") or now
                    occ_sp = chrono_occurrence(plain_s, resolve_temporal_spans(plain_s, ref_m))
                    if occ_sp is not None and occ_sp.start is not None:
                        r["occurrence_start"] = float(occ_sp.start)
                        occ = float(occ_sp.start)
                if "normalized_text" not in r or (occ is not None and "occurrence:" not in str(r.get("normalized_text") or "")):
                    base_txt = str(r.get("plain") or r.get("text") or "")
                    if occ is not None:
                        iso_occ = time.strftime("%Y-%m-%d", time.gmtime(float(occ)))
                        r["normalized_text"] = f"{base_txt} | occurrence: {iso_occ}"
                    else:
                        r["normalized_text"] = base_txt
                r["temporal_weight"] = 1.0
                r["bipolar_weight"] = 1.0
                q_low = query.casefold()
                ent_hit = any(normalize_entity(zk) and normalize_entity(zk) in q_low for zk in (r.get("entity_z_keys") or ()))
                r["entity_anchor"] = bool(ent_hit)
                plain_r = str(r.get("plain") or "")
                sp_r = r.get("speaker") if r.get("speaker") not in ("user", "assistant", "system", None) else None
                if sp_r is None and ":" in plain_r[:32]:
                    sp_cand = plain_r.split(":", 1)[0].strip()
                    if sp_cand and len(sp_cand) <= 24:
                        sp_r = sp_cand
                elif sp_r is None and "：" in plain_r[:20]:
                    sp_cand = plain_r.split("：", 1)[0].strip()
                    if sp_cand and len(sp_cand) <= 16:
                        sp_r = sp_cand
                pref = explicit_preference(plain_r, sp_r) if r.get("role") != "assistant" else None
                r["explicit_preference"] = pref
                r["preference_priority"] = bool(pref is not None and _PREF_QUERY_RE.search(query))
                is_tab = bool(r.get("is_taboo"))
                person_ents = [normalize_entity(zk) for zk in (r.get("entity_z_keys") or ()) if str(zk).startswith(("人物:", "person:"))]
                if sp_r:
                    person_ents.append(sp_r.split()[0].casefold())
                if person_ents:
                    speaker_ok = any(p and p in q_low for p in person_ents) or (" i " in f" {q_low} ") or ("我" in query)
                else:
                    speaker_ok = True
                if is_tab and _TABOO_QUERY_RE.search(query) and not ti.is_historical and speaker_ok:
                    r["attention_weight"] = 1.35
                else:
                    r["attention_weight"] = 1.0
                if r.get("status") == "superseded":
                    r["status_weight"] = 1.0 if ti.is_historical else float(self.superseded_weight)
                    r.setdefault("state_tag", "[历史快照]" if ti.is_historical else "[历史已变更]")
                else:
                    r.setdefault("status_weight", 1.0)
                exp_ts = r.get("expires_at")
                if exp_ts is not None and float(exp_ts) > now and (r.get("valid_from") is None or float(r["valid_from"]) <= now):
                    iso_exp = time.strftime("%Y-%m-%d", time.gmtime(float(exp_ts)))
                    r["temporary_priority"] = True
                    r["state_tag"] = f"[临时生效至 {iso_exp}]"

        _enrich_candidates(ranked)

        # Include superseded facts from root_fact_id chains when non-historical query still wants superseded peers for FixedScores/status_weight
        if not ti.is_historical and ranked and self.reranker is not None and type(self.reranker) is not CalibratedLocalReranker:
            seen_ids = {r["id"] for r in ranked}
            hist_peers = self.store.historical_versions([r["id"] for r in ranked], scope=(user_id, agent_id, session_id))
            for hp in hist_peers:
                if hp["id"] not in seen_ids and (eff_filters is None or eff_filters.matches(hp)):
                    hp_copy = dict(hp)
                    hp_copy["status_weight"] = float(self.superseded_weight)
                    hp_copy["state_tag"] = "[历史已变更]"
                    hp_copy["temporal_weight"] = 1.0
                    hp_copy.setdefault("text", hp_copy.get("plain") or "")
                    hp_copy.setdefault("rrf_norm", 0.5)
                    ranked.append(hp_copy)
                    seen_ids.add(hp["id"])

        # Strict version filtering & version grade annotation
        if q_vers:
            matched: list[dict[str, Any]] = []
            mismatch_count = 0
            for r in ranked:
                txt = r.get("plain") or r.get("text") or ""
                has_v, ok_v = _version_matches_text(q_vers, txt)
                if ok_v:
                    best_grade = r.get("version_grade")
                    if not best_grade:
                        mem_vs = extract_versions(txt)
                        grades = [score_version_match(qv, mv) for qv in q_vers for mv in mem_vs]
                        grades.sort(key=lambda g: g.confidence, reverse=True)
                        if grades:
                            best_grade = grades[0].match_type
                            r["version_grade"] = best_grade
                    if best_grade == "UNDERSPECIFIED" and "粒度不足" not in str(r.get("text") or ""):
                        r["text"] = f"[版本粒度不足] {r.get('text') or txt}"
                    r["exact_ident_hit"] = 1
                    matched.append(r)
                elif has_v:
                    mismatch_count += 1
            # When an exact version match exists for a single '==' version query, filter out non-exact contained patches (e.g. v3.11.1 when v3.11 exact exists)
            seen_ver_ids = {r["id"] for r in ranked}
            if len(q_vers) == 1 and q_vers[0].qualifier_op == "==":
                has_exact = any(str(r.get("version_grade") or "").startswith("EXACT") for r in matched)
                if has_exact:
                    exact_only = [r for r in matched if str(r.get("version_grade") or "").startswith("EXACT")]
                    mismatch_count += len(matched) - len(exact_only)
                    matched = exact_only
                for cand_r in self.store.search_rules_fts(query, user_id=user_id, agent_id=agent_id, session_id=session_id, include_superseded=ti.is_historical, include_cold=eff_include_cold, top_n=40):
                    if cand_r["id"] in seen_ver_ids:
                        continue
                    seen_ver_ids.add(cand_r["id"])
                    c_txt = cand_r.get("plain") or ""
                    hv, ov = _version_matches_text(q_vers, c_txt)
                    if hv:
                        if not ov:
                            mismatch_count += 1
                        elif has_exact:
                            mvs = extract_versions(c_txt)
                            if not any(score_version_match(q_vers[0], mv).match_type.startswith("EXACT") for mv in mvs):
                                mismatch_count += 1
            gate_stats["version_mismatch_count"] = mismatch_count
            ranked = matched
            if not ranked:
                gate_stats["empty_reason"] = "no_exact_version"

        # Deduplicate raw_turn hits that already have a structured rule for the exact same source_turn_id
        rule_turn_ids = {
            int(t)
            for r in ranked
            if not str(r.get("id", "")).startswith("turn:") and r.get("memory_type") != "observation"
            for t in (r.get("source_turn_ids") or ())
        }
        deduped: list[dict[str, Any]] = []
        for r in ranked:
            fid = str(r.get("id") or "")
            if fid.startswith("turn:") and fid.split(":", 1)[1].isdigit() and int(fid.split(":", 1)[1]) in rule_turn_ids:
                continue
            deduped.append(r)
        ranked = deduped[:40]

        # Shared RerankBudget across reconstructive passes + remote fallback support
        pair_limit = getattr(self.reranker, "wide_pair_limit", None)
        ce_budget = RerankBudget(int(pair_limit)) if pair_limit is not None else None
        total_ce_scored = 0

        def _score_and_gate(cands: list[dict[str, Any]], *, record_trace: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            nonlocal total_ce_scored
            if not cands:
                return [], {"candidate_count": 0}
            fused_ids = [r["id"] for r in cands]
            sessions_map = {r["id"]: str(r.get("session_id") or "default") for r in cands}
            reranker_used = self.reranker
            fallback_triggered = False
            scored_ids: list[str] = []
            rerank_calls = 0

            def _call_reranker(q: str, rows: list[dict[str, Any]]) -> list[float]:
                nonlocal reranker_used, fallback_triggered, rerank_calls
                rerank_calls += 1
                try:
                    return list(reranker_used.score(q, rows))
                except Exception:
                    fallback_triggered = True
                    reranker_used = CalibratedLocalReranker()
                    return list(reranker_used.score(q, rows))

            if reranker_used is not None:
                if ce_budget is not None:
                    scores, scored_ids = ce_budget.score(query, cands, _call_reranker)
                    total_ce_scored += len(scored_ids)
                else:
                    scores = _call_reranker(query, cands)
                    scored_ids = [r["id"] for r in cands]
                    total_ce_scored += len(scored_ids)
                is_custom = type(reranker_used) is not CalibratedLocalReranker
                for r, sc in zip(cands, scores):
                    ce = float(sc)
                    sw = float(r.get("status_weight", 1.0))
                    if is_custom:
                        r["ce_score"] = ce
                        r["status_weight"] = sw
                        r["final_score"] = ce * sw
                    else:
                        if r.get("is_taboo") or r.get("is_constraint") or r.get("exact_ident_hit") or r.get("temporal_match"):
                            r["ce_score"] = max(float(r.get("ce_score") or 0.0), ce)
                            if r.get("zone") != "BELT":
                                r["final_score"] = max(float(r.get("final_score") or 0.0), ce) * sw
                        else:
                            r["ce_score"] = ce
                            if r.get("zone") != "BELT":
                                r["final_score"] = (0.75 * ce + 0.25 * float(r.get("rrf_norm") or 0.0)) * sw
                    if r.get("temporary_priority"):
                        r["final_score"] = max(float(r.get("final_score") or 0.0), 1.0)
                # Read-only cross-session temporal competition for active competing facts on current-state queries
                if not ti.is_historical and len(cands) >= 2:
                    active_cands = [r for r in cands if r.get("status") != "superseded"]
                    roles = temporal_competition(active_cands, {}, query, [float(r.get("ce_score") or 0.0) for r in active_cands]) if len(active_cands) >= 2 else {}
                    for r in active_cands:
                        role_val = roles.get(r["id"])
                        if role_val == "latest":
                            r["temporal_role"] = "latest"
                            r["temporal_weight"] = 1.12
                            r["final_score"] = float(r.get("final_score") or 0.0) * 1.12
                        elif role_val == "older":
                            r["temporal_role"] = "older"
                            r["temporal_weight"] = 0.65
                            r["state_tag"] = "[可能已过时/较早记录]"
                            r["final_score"] = float(r.get("final_score") or 0.0) * 0.65
                if not q_vers:
                    cands.sort(
                        key=lambda x: (
                            not bool(x.get("temporary_priority")),
                            not bool(x.get("preference_priority")),
                            -(float(x.get("attention_weight") or 1.0) > 1.0),
                            -float(x.get("final_score") or 0.0),
                        )
                    )

            reranked_ids = [r["id"] for r in cands]
            ce_map = {r["id"]: float(r.get("ce_score") or 0.0) for r in cands}
            calibrated = bool(getattr(reranker_used, "is_calibrated", False))
            tau_val = 0.18 if (calibrated and type(reranker_used) is not CalibratedLocalReranker and not fallback_triggered) else 0.12
            kept, p_stats = precision_gate(
                cands,
                tau_abs=tau_val,
                allow_empty_recall=self.allow_empty_recall,
                cliff_ratio=self.cliff_ratio,
                belt_prune_ratio=0.35,
                min_keep=1,
                is_calibrated=calibrated,
                top_k=int(top_k or 10),
            )
            p_stats["candidate_count"] = len(cands)
            p_stats["tau_abs"] = tau_val
            if fallback_triggered:
                p_stats["reranker_fallback"] = True
            if pair_limit is not None:
                p_stats["ce_pair_limit"] = int(pair_limit)
                p_stats["ce_pairs_scored"] = total_ce_scored
            if record_trace and _trace is not None:
                _trace.append({
                    "fused": fused_ids,
                    "ce_scores": ce_map,
                    "ce_scored_ids": scored_ids,
                    "rerank_calls": rerank_calls,
                    "reranked": reranked_ids,
                    "gate_input": reranked_ids,
                    "gate_kept": [r["id"] for r in kept],
                    "packing_input": [r["id"] for r in kept],
                    "packed": [r["id"] for r in kept],
                    "sessions": sessions_map,
                })
            return kept, p_stats

        if ranked:
            ranked, p_stats = _score_and_gate(ranked, record_trace=True)
            gate_stats = {**gate_stats, **p_stats}

        # Reconstructive 2nd pass: uncovered-facet lexical follow-up (zero extra reranker calls) or bridge_keys expansion
        bridges: list[str] = []
        reconstructed_flag = False
        qplan_cov = res.get("query_plan")
        facets_cov = list((getattr(qplan_cov, "parsed", None) or {}).get("facets") or ())
        facet_followup_ran = False
        if mode == "reconstructive" and facets_cov and ranked and not ti.is_historical:
            req_ent_f = any(r.get("entity_anchor") for r in ranked)
            uncovered = [f for f in facets_cov if not supported_facet([f], ranked, require_entity=req_ent_f)]
            if uncovered:
                existing_ids = {r["id"] for r in ranked}
                for uf in uncovered:
                    fq = facet_search_query(query, uf)
                    extra_hits = self.store.search_lexical(
                        fq,
                        user_id=user_id,
                        agent_id=agent_id,
                        session_id=session_id,
                        include_superseded=ti.is_historical,
                        include_cold=eff_include_cold,
                        filters=eff_filters,
                        top_n=self.per_channel_k,
                    )
                    added_uf = []
                    for hit in extra_hits:
                        if hit["id"] in existing_ids:
                            continue
                        hcopy = dict(hit)
                        hcopy["facet_followup"] = True
                        hcopy["ce_score"] = max(float(hcopy.get("ce_score") or 0.0), 0.7)
                        hcopy["final_score"] = max(float(hcopy.get("final_score") or 0.0), 0.7)
                        existing_ids.add(hcopy["id"])
                        added_uf.append(hcopy)
                    if added_uf:
                        _enrich_candidates(added_uf)
                        ranked.extend(added_uf)
                        reconstructed_flag = True
                        facet_followup_ran = True
        if mode == "reconstructive" and ranked and not facet_followup_ran:
            bridges = list(bridge_keys(query, ranked))
            if bridges:
                reconstructed_flag = True
                secondary = self.store.search_entity_inverted(
                    bridges,
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    include_superseded=ti.is_historical,
                    include_cold=eff_include_cold,
                    filters=eff_filters,
                    top_n=max(self.per_channel_k, 10),
                )
                _enrich_candidates(secondary)
                merged = merge_passes(ranked, secondary)
                re_kept, re_stats = _score_and_gate(merged, record_trace=True)
                gate_stats = {**gate_stats, **re_stats}
                ranked = select_bridged(query, ranked, re_kept, bridges)

        if top_k is not None:
            ranked = ranked[: int(top_k)]

        # Compute decay_factor & optionally update hit statistics when mutate_stats=True
        for r in ranked:
            if r.get("is_constraint") or r.get("memory_type") == "procedural" or ti.is_historical:
                r["decay_factor"] = 1.0
            else:
                last_t = float(r.get("updated_at") or r.get("ingest_time") or now)
                age_days = max(0.0, (now - last_t) / 86400.0)
                r["decay_factor"] = float(0.5 ** (age_days / 30.0))
        if mutate_stats:
            self.store.increment_hit_counts([r["id"] for r in ranked], accessed_at=now)

        # Calendar window preference (prefer narrower resolved query span e.g. 2024-06 over broad year, matching occurrence_start first!)
        if (win_lo is not None or win_hi is not None) and ranked:
            def _in_ti_window(item: dict[str, Any]) -> int:
                for prio, ts_key in ((2, "occurrence_start"), (1, "event_time_start")):
                    val = item.get(ts_key)
                    if val is None:
                        continue
                    v = float(val)
                    if (win_lo is None or v >= float(win_lo)) and (win_hi is None or v <= float(win_hi)):
                        return prio
                return 0

            scored_win = [(r, _in_ti_window(r)) for r in ranked]
            in_win = [r for r, p in sorted(scored_win, key=lambda x: -x[1]) if p > 0]
            out_win = [r for r, p in scored_win if p == 0]
            if in_win:
                for r in in_win:
                    r["temporal_match"] = True
                    if ti.is_historical:
                        r["decay_factor"] = 1.0
                        r["temporal_role"] = None
                ranked = [*in_win, *out_win]

        # Ordinal / historical revision travel (e.g. "在第二次修改预算之前", "Where did Alex live earliest?")
        rev_target = ti.rev_index if ti.rev_index is not None else travel_revision(query)
        if (ti.is_historical or rev_target is not None) and (rev_target is not None or ti.order_hint in ("earliest", "latest", "previous")):
            all_hist = self.store.snapshot(
                scope=(user_id, agent_id, session_id),
                include_superseded=True,
                include_cold=True,
                include_derived=False,
            )
            tids_all = [t for r in all_hist for t in (r.get("source_turn_ids") or ())]
            trows = {int(t["turn_id"]): t for t in self.store.raw_turns_by_ids(tids_all, user_id=user_id, agent_id=agent_id, session_id=session_id)}
            chains_by_key: dict[str, list[dict[str, Any]]] = {}
            for r in all_hist:
                skey = None
                for st in r.get("source_turn_ids") or ():
                    tr = trows.get(int(st))
                    if tr and tr.get("slot_key"):
                        skey = f"slot:{tr['slot_key']}"
                        break
                if skey is None and r.get("root_fact_id"):
                    skey = f"root:{r['root_fact_id']}"
                if skey:
                    chains_by_key.setdefault(skey, []).append(r)
            chain_member_ids = {r["id"] for ch in chains_by_key.values() if len(ch) >= 2 for r in ch}
            # Bridge ONLY from non-chain anchor facts using 2+-char tokens so single-char CJK ('前') never falsely bridges!
            def _tok2(text_s: str) -> set[str]:
                return {t for t in tokenize_for_fts(text_s).split() if len(t) >= 2}

            q_tok2 = _tok2(query)
            bridge_terms = set(q_tok2)
            for row in all_hist:
                if row["id"] in chain_member_ids:
                    continue
                r_tok2 = _tok2(strip_step_tags(row.get("plain") or ""))
                if q_tok2 & r_tok2:
                    bridge_terms.update(r_tok2)
            best_chain: list[dict[str, Any]] = []
            best_overlap = -1
            for skey, ch in chains_by_key.items():
                if len(ch) < 2:
                    continue
                ch_text = " ".join(r.get("plain") or "" for r in ch)
                ov = len(bridge_terms & _tok2(ch_text))
                if ov > best_overlap:
                    best_overlap = ov
                    best_chain = sorted(ch, key=lambda x: (float(x.get("event_time_start") or 0.0), float(x.get("ingest_time") or 0.0), x["id"]))
            if best_chain:
                if ti.order_hint == "earliest" and rev_target is None:
                    # Order full chain chronologically by event_time_start ASC while preserving CE scores
                    score_by_id = {r["id"]: r for r in ranked}
                    ordered_chain = []
                    for item in best_chain:
                        c = dict(score_by_id.get(item["id"], item))
                        c["decay_factor"] = 1.0
                        if c.get("status") == "superseded":
                            c["state_tag"] = "[历史快照]"
                            c["status_weight"] = 1.0
                            c["final_score"] = float(c.get("ce_score", 1.0))
                        ordered_chain.append(c)
                    ch_ids = {c["id"] for c in ordered_chain}
                    ranked = [*ordered_chain, *[r for r in ranked if r["id"] not in ch_ids]]
                else:
                    chosen = None
                    if isinstance(rev_target, int):
                        chosen = best_chain[min(max(0, rev_target), len(best_chain) - 1)]
                    elif rev_target == "previous" or ti.order_hint == "previous":
                        chosen = best_chain[-2] if len(best_chain) >= 2 else best_chain[0]
                    elif ti.order_hint == "latest":
                        chosen = best_chain[-1]
                    if chosen is not None:
                        chosen_copy = dict(chosen)
                        chosen_copy["decay_factor"] = 1.0
                        chosen_copy["state_tag"] = "[历史快照]"
                        chosen_copy["status_weight"] = 1.0
                        chosen_copy["ce_score"] = 1.0
                        chosen_copy["final_score"] = 1.0
                        chosen_copy["entity_anchor"] = True
                        chosen_copy["temporal_match"] = True
                        ranked = [chosen_copy, *[r for r in ranked if r["id"] != chosen_copy["id"]]]

        # Facet coverage packing (distinct facets ahead of duplicate sessions) when query has explicit facets
        qplan_cov = res.get("query_plan")
        facets_cov = list((getattr(qplan_cov, "parsed", None) or {}).get("facets") or ())
        if facets_cov and ranked and not ti.is_historical:
            # Prefer entity-aligned facts when query names a specific speaker (e.g. Alice vs Bob)
            if any(r.get("entity_anchor") for r in ranked):
                ranked = [r for r in ranked if r.get("entity_anchor")] + [r for r in ranked if not r.get("entity_anchor")]
            ranked = cover_evidence(
                ranked,
                facets_cov,
                query,
                aggregate=False,
                require_entity=any(r.get("entity_anchor") for r in ranked),
                tau=0.0,
                top_k=max(int(top_k or 10), len(facets_cov)),
                token_budget=eff_budget,
            )
            if top_k is not None:
                ranked = ranked[: int(top_k)]

        # Enforce token_budget via shared _fit_context (also observed by eval/online_trace packing_replay!)
        fitted = _fit_context(ranked, max(int(top_k or 10), len(ranked)), eff_budget) if ranked else []
        if _trace is not None and _trace:
            _trace[-1]["packed"] = [r["id"] for r in fitted]

        drilldown_turns: list[dict[str, Any]] = []
        if include_raw_turns and fitted:
            tids_dd = [int(t) for r in fitted[:3] for t in (r.get("source_turn_ids") or ())]
            if tids_dd:
                drilldown_turns = self.store.get_turn_window(tids_dd, window=0, user_id=user_id, agent_id=agent_id, session_id=session_id)

        qplan = res.get("query_plan")
        parsed_q = dict(getattr(qplan, "parsed", None) or {"query": query, "entities": []})
        if ti.is_historical:
            parsed_q["query_type"] = "TIME_TRAVEL"
        outer_items = [r for r in fitted if r.get("zone") == "OUTER"]
        inner_items = [r for r in fitted if r.get("zone") != "OUTER"]
        ctx_text = "\n".join(str(r.get("text") or r.get("plain") or "") for r in fitted)

        return {
            **res,
            "route": TASK,
            "ranked": fitted,
            "hits": fitted,
            "inner": inner_items,
            "outer": outer_items,
            "drilldown_turns": drilldown_turns,
            "outer_triggered_count": len(outer_items),
            "belt_pruned_count": int(gate_stats.get("belt_pruned_count", 0)),
            "belt_compressed_count": 0,
            "parsed_query": parsed_q,
            "temporal_intent": temporal_meta,
            "reconstructed": reconstructed_flag,
            "bridge_entities": bridges,
            "entity_fallback": (not bool(parsed_q.get("entities"))) and bool(fitted),
            "empty_retrieval": not fitted,
            "empty_recall": not fitted,
            "gate_stats": gate_stats,
            "matched_entities": list(res.get("matched_entities") or ()),
            "scope": {"user_id": user_id, "agent_id": agent_id, "session_id": session_id},
            "epistemic_scopes": eff_scopes,
            "validity_as_of": eff_as_of,
            "context": ctx_text,
            "retrieval_ms": float(res.get("retrieval_ms") or round((time.perf_counter() - t0) * 1000.0, 3)),
        }

    recall = retrieve
    search = retrieve

    def search_vector(self, query: str, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None, top_n: int = 10, **kwargs: Any) -> list[dict[str, Any]]:
        return self.store.search_vector_topk(query, user_id=user_id, agent_id=agent_id, session_id=session_id, top_n=top_n, **kwargs)

    def search_z_hash(self, entities, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None, top_n: int = 10) -> list[dict[str, Any]]:
        return self.store.search_entity_inverted(entities, user_id=user_id, agent_id=agent_id, session_id=session_id, top_n=top_n)

    def has_facts(self, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> bool:
        if session_id is not None:
            return bool(self.store.snapshot(scope=(user_id, agent_id, session_id), include_superseded=True, include_cold=True))
        return self.store.has_structured_facts(user_id=user_id, agent_id=agent_id) or bool(
            self.store.conn.execute(
                "SELECT 1 FROM raw_turns WHERE user_id=? AND agent_id=? AND status='active' LIMIT 1",
                (user_id, agent_id),
            ).fetchone()
        )

    def build_context(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        task_id: str | None = None,
        include_short_term: bool = True,
        timestamp: float | None = None,
        reference_time: float | None = None,
        mode: str = "single_query",
        top_k: int | None = None,
        token_budget: int | None = 2048,
        packing_mode: str | None = None,
        filters: RecallFilter | None = None,
        scopes: list[str] | tuple[str, ...] | None = None,
        drilldown_top_n: int = 2,
        drilldown_window: int = 1,
        flush_pending: bool = False,
        _trace: list[dict[str, Any]] | None = None,
        **_ignored,
    ) -> dict[str, Any]:
        eff_budget = 2048 if token_budget is None else int(token_budget)
        now = self._coerce_ts(reference_time if reference_time is not None else timestamp)
        snap = self.store.get_core_snapshot(user_id=user_id, agent_id=agent_id)
        prefix = render_prefix(snap)
        if estimate_tokens(prefix) > eff_budget:
            raise ValueError("token_budget is smaller than the stable system prefix")

        ret = self.retrieve(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            reference_time=now,
            mode=mode,
            top_k=top_k,
            token_budget=eff_budget,
            packing_mode=packing_mode,
            filters=filters,
            scopes=scopes,
            flush_pending=flush_pending,
            _trace=_trace,
        )

        # Prepare active task workspace & recent session turns for assemble_context()
        ws_bundle: dict[str, Any] | None = None
        if task_id is not None and session_id is not None:
            key = (user_id, agent_id, session_id, task_id)
            task = self.store.task(key)
            if task is not None and (task.get("expires_at") is None or now < float(task["expires_at"])):
                ws_items = self.store.task_items(key, limit=20, as_of=now)
                ws_bundle = {**task, "items": ws_items}

        recent_turns: list[dict[str, Any]] = []
        if include_short_term and session_id is not None:
            raw_recent = self.store.get_recent_turns(
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                limit=self.working_window,
                include_buffered=True,
            )
            recent_turns = [r for r in raw_recent if r.get("expires_at") is None or float(r["expires_at"]) > now]

        assembled = assemble_context(
            self.store,
            ret,
            prefix=prefix,
            token_budget=eff_budget,
            drilldown_top_n=int(drilldown_top_n),
            drilldown_window=int(drilldown_window),
            query=query,
            workspace=ws_bundle,
            recent=recent_turns,
        )
        # Ensure every evidence_map entry exposes user_id/agent_id cleanly
        for ev in assembled["evidence_map"].values():
            ev.setdefault("user_id", user_id)
            ev.setdefault("agent_id", agent_id)
        if _trace is not None and _trace:
            _trace[-1]["packed"] = [item["id"] for item in assembled["items"] if item["kind"] == "fact"]
        return {**ret, **assembled}

    def _select_grounded_answer(
        self,
        query: str,
        bundle: dict[str, Any],
        *,
        task_id: str | None = None,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        stage_provisional: bool = False,
    ) -> dict[str, Any]:
        evidence_map: dict[str, dict[str, Any]] = bundle.get("evidence_map") or {}
        q_vers = extract_versions(query)
        q_stems = stem_terms(query)
        gate_stats = dict(bundle.get("gate_stats") or {})
        ranked_list = list(bundle.get("ranked") or ())
        facets = list((bundle.get("parsed_query") or {}).get("facets") or ())
        ans_facets: dict[str, list[str]] = {}
        unans_facets: list[str] = []
        req_ent_ans = any(r.get("entity_anchor") for r in ranked_list)
        for f in facets:
            supporting: list[str] = []
            for r in ranked_list:
                if supported_facet([f], [r], require_entity=req_ent_ans):
                    fid = str(r["id"])
                    supporting.append(fid if fid.startswith("turn:") else f"fact:{fid}")
            if supporting:
                ans_facets[f] = supporting
            else:
                unans_facets.append(f)
        is_partial = bool(ans_facets) and bool(unans_facets)
        facet_meta = {"answered_facets": ans_facets, "unanswered_facets": unans_facets, "partial": is_partial}

        # Collect verified candidate evidence entries (facts/turns verified by default; working items require tool/user verification)
        def _is_verified_ev(entry: dict[str, Any]) -> bool:
            kind = entry.get("kind")
            if kind in {"working_item", "item"}:
                return entry.get("verification_status") in {"user_confirmed", "tool_verified"}
            v = entry.get("verification_status")
            return v is None or v in {"verified", "user_confirmed", "tool_verified"}

        valid_evidence: list[tuple[str, dict[str, Any]]] = []
        seen_eids: set[str] = set()
        for eid, entry in evidence_map.items():
            canon = str(entry.get("evidence_id") or eid)
            if canon in seen_eids:
                continue
            seen_eids.add(canon)
            if not _is_verified_ev(entry):
                continue
            valid_evidence.append((canon, entry))

        # Custom non-Mock LLM synthesis + strict citation verification
        if type(self.llm) is not MockLLMClient:
            prompt = f"慢系统综合推理与作答器\n# Input\nQuery: {query}\nContext:\n{bundle.get('dynamic_memory', '')}"
            raw_out = self.llm.complete(prompt)
            try:
                parsed = json.loads(raw_out) if isinstance(raw_out, str) else {}
            except Exception:
                parsed = {}
            verified_claims: list[dict[str, Any]] = []
            provisional_ids: list[str] = []
            for claim in parsed.get("claims") or ():
                ctext = str(claim.get("text") or "").strip()
                c_eids = [str(e) for e in (claim.get("evidence_ids") or ())]
                ok_eids = []
                for eid in c_eids:
                    ev = evidence_map.get(eid) or evidence_map.get(f"fact:{eid}")
                    if ev is None or not _is_verified_ev(ev):
                        continue
                    ev_txt = str(ev.get("plain") or ev.get("text") or "")
                    if q_vers and not _version_matches_text(q_vers, ev_txt)[1]:
                        continue
                    if supports_claim(ctext, ev_txt):
                        ok_eids.append(str(ev.get("evidence_id") or eid))
                if ok_eids:
                    verified_claims.append({"text": ctext, "evidence_ids": ok_eids})
                elif stage_provisional and task_id is not None and session_id is not None and ctext:
                    valid_refs = [eid for eid in c_eids if eid in evidence_map]
                    pid = self.record_provisional_claim(
                        task_id,
                        ctext,
                        valid_refs,
                        user_id=user_id,
                        agent_id=agent_id,
                        session_id=session_id,
                    )
                    provisional_ids.append(pid)
            if verified_claims:
                resp = str(parsed.get("final_answer") or verified_claims[0]["text"])
                return {**bundle, **facet_meta, "response": resp, "claims": verified_claims, "abstained": False, "provisional_item_ids": provisional_ids}
            return {
                **bundle,
                **facet_meta,
                "response": "No relevant memory found.",
                "claims": [],
                "abstained": True,
                "gate_stats": gate_stats,
                "provisional_item_ids": provisional_ids,
            }

        # Deterministic offline reader over verified evidence (version-strict + relevance-checked)
        if ranked_list and ranked_list[0].get("state_tag") == "[历史快照]":
            top_hist = ranked_list[0]
            hist_txt = strip_step_tags(top_hist.get("plain") or top_hist.get("text") or "").strip()
            return {
                **bundle,
                **facet_meta,
                "response": hist_txt,
                "claims": [{"text": hist_txt, "evidence_ids": [f"fact:{top_hist['id']}"]}],
                "abstained": False,
                "gate_stats": gate_stats,
                "provisional_item_ids": [],
            }
        scored: list[tuple[float, str, str]] = []
        wants_number = bool(re.search(r"多少|几|预算|价格|费用|金额|年龄|距离|how\s+many|how\s+much|budget|cost|price", query, re.I))
        # Precompute stems for each verified candidate so true 2-hop bridges (A covers q_term1 -> bridge -> B covers q_term2) win!
        cand_stems = [(eid, entry, stem_terms(entry["text"])) for eid, entry in valid_evidence]
        for eid, entry, t_stems in cand_stems:
            txt = entry["text"]
            if q_vers:
                has_v, ok_v = _version_matches_text(q_vers, txt)
                if not ok_v:
                    continue
                txt = _filter_clauses_for_versions(txt, q_vers)
            q_hit = q_stems & t_stems
            overlap = len(q_hit)
            if not q_vers and overlap == 0:
                continue
            # True complementary 2-hop bridge: neither candidate's query hits are a subset of the other,
            # AND they share non-query bridge terms linking entity -> target attribute
            bridge_ov = 0
            for other_eid, _, o_stems in cand_stems:
                if other_eid == eid:
                    continue
                other_q_hit = q_stems & o_stems
                if (q_hit - other_q_hit) and (other_q_hit - q_hit):
                    shared_bridge = (o_stems & t_stems) - q_stems
                    if shared_bridge:
                        bridge_ov = max(bridge_ov, len(shared_bridge))
            num_bonus = 0.25 if (wants_number and re.search(r"\d+", txt)) else 0.0
            bridge_bonus = 0.35 * min(bridge_ov, 2)
            priority = 0.2 if eid.startswith("item:") else (0.1 if eid.startswith("turn:") else 0.0)
            scored.append((overlap / max(1, len(q_stems)) + bridge_bonus + num_bonus + priority, eid, txt))

        if not scored:
            if q_vers:
                gate_stats["empty_reason"] = "no_exact_version"
            # Fall back to unified answer when no version constraint & we have active facts
            if not q_vers and bundle.get("ranked"):
                u_ans = self._unified.answer(
                    query,
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    reference_time=self._now(),
                )
                return {**bundle, **facet_meta, **u_ans, "abstained": u_ans.get("response") == "No relevant memory found."}
            return {
                **bundle,
                **facet_meta,
                "response": "No relevant memory found.",
                "claims": [],
                "abstained": True,
                "gate_stats": gate_stats,
                "provisional_item_ids": [],
            }

        scored.sort(key=lambda x: (-x[0], x[1]))
        best_score, best_eid, best_txt = scored[0]
        if best_score < 0.2 and not q_vers:
            return {
                **bundle,
                **facet_meta,
                "response": "No relevant memory found.",
                "claims": [],
                "abstained": True,
                "gate_stats": gate_stats,
                "provisional_item_ids": [],
            }
        # Multi-facet / multi-evidence claims when answered_facets or multiple top preferences/allergies are verified
        claims_out: list[dict[str, Any]] = []
        resp_parts: list[str] = []
        if facets:
            if not ans_facets:
                return {
                    **bundle,
                    **facet_meta,
                    "response": "No relevant memory found.",
                    "claims": [],
                    "abstained": True,
                    "gate_stats": gate_stats,
                    "provisional_item_ids": [],
                }
            for f, eids in ans_facets.items():
                ev0 = evidence_map.get(eids[0])
                ftxt = strip_step_tags((ev0 or {}).get("plain") or (ev0 or {}).get("text") or best_txt).strip()
                claims_out.append({"text": ftxt, "evidence_ids": eids})
                if ftxt not in resp_parts:
                    resp_parts.append(ftxt)
            resp_str = " ".join(resp_parts)
            if unans_facets:
                resp_str = f"{resp_str} (could not verify: {', '.join(unans_facets)})"
            return {
                **bundle,
                **facet_meta,
                "response": resp_str,
                "claims": claims_out,
                "abstained": False,
                "gate_stats": gate_stats,
                "provisional_item_ids": [],
            }
        # Include all verified supporting facts for preference / allergy multi-evidence questions
        if _PREF_QUERY_RE.search(query) or _TABOO_QUERY_RE.search(query):
            for sc_v, eid_v, txt_v in scored[:4]:
                if sc_v >= max(0.2, best_score * 0.5):
                    claims_out.append({"text": txt_v, "evidence_ids": [eid_v]})
                    if txt_v not in resp_parts:
                        resp_parts.append(txt_v)
            if claims_out:
                return {
                    **bundle,
                    **facet_meta,
                    "response": " ".join(resp_parts),
                    "claims": claims_out,
                    "abstained": False,
                    "gate_stats": gate_stats,
                    "provisional_item_ids": [],
                }
        return {
            **bundle,
            **facet_meta,
            "response": best_txt,
            "claims": [{"text": best_txt, "evidence_ids": [best_eid]}],
            "abstained": False,
            "gate_stats": gate_stats,
            "provisional_item_ids": [],
        }

    def _answer_from_context(self, query: str, bundle: dict[str, Any]) -> dict[str, Any]:
        return self._select_grounded_answer(query, bundle, stage_provisional=False)

    def answer(
        self,
        query: str,
        *,
        retrieved: dict[str, Any] | None = None,
        task_id: str | None = None,
        include_short_term: bool = True,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        timestamp: float | None = None,
        reference_time: float | None = None,
        token_budget: int | None = 2048,
        **_ignored,
    ) -> dict[str, Any]:
        if retrieved is not None:
            r_scope = retrieved.get("scope") or {}
            if r_scope.get("user_id") and r_scope["user_id"] != user_id:
                raise ValueError("retrieved result belongs to a different user")
            if retrieved.get("route") == CASUAL:
                return {**retrieved, "response": "", "claims": [], "abstained": True}
            if task_id is None and "evidence_map" not in retrieved:
                if retrieved.get("empty_recall") or not retrieved.get("ranked"):
                    return {**retrieved, "response": "No relevant memory found.", "claims": [], "abstained": True}
                # Enforce lexical/entity relevance before speaking a retrieved fact (prevents leaking unrelated secrets!)
                top = retrieved["ranked"][0]
                txt = strip_step_tags(top.get("plain") or top.get("text") or "").strip()
                q_tok2 = {t for t in tokenize_for_fts(query).split() if len(t) >= 2 and not any(ch in "的了是有在和与对" for ch in t)}
                t_tok2 = {t for t in tokenize_for_fts(txt).split() if len(t) >= 2 and not any(ch in "的了是有在和与对" for ch in t)}
                has_cjk_q = bool(re.search(r"[\u4e00-\u9fff]", query))
                if has_cjk_q and not top.get("entity_anchor") and not top.get("temporal_match") and top.get("state_tag") != "[历史快照]" and len(q_tok2 & t_tok2) < 2:
                    return {**retrieved, "response": "No relevant memory found.", "claims": [], "abstained": True}
                return {
                    **retrieved,
                    "response": txt,
                    "claims": [{"text": txt, "evidence_ids": [top["id"]]}],
                    "abstained": False,
                }
        bundle = self.build_context(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            task_id=task_id,
            include_short_term=include_short_term,
            timestamp=timestamp,
            reference_time=reference_time,
            token_budget=token_budget,
        )
        if bundle.get("route") == CASUAL:
            return {**bundle, "response": "", "claims": [], "abstained": True}
        return self._select_grounded_answer(
            query,
            bundle,
            task_id=task_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            stage_provisional=False,
        )

    def reflect(
        self,
        query: str,
        *,
        task_id: str | None = None,
        include_short_term: bool = True,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        timestamp: float | None = None,
        reference_time: float | None = None,
        token_budget: int | None = 2048,
        **_ignored,
    ) -> dict[str, Any]:
        bundle = self.build_context(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            task_id=task_id,
            include_short_term=include_short_term,
            timestamp=timestamp,
            reference_time=reference_time,
            mode="reconstructive",
            token_budget=token_budget,
        )
        ranked_ev = list(bundle.get("ranked") or ())
        if re.search(r"\bhow\s+many\s+days\s+between\b", query, re.I):
            dated = [r for r in ranked_ev if r.get("occurrence_start") is not None]
            if len(dated) >= 2:
                pair = sorted(dated[:2], key=lambda r: float(r["occurrence_start"]))
                days = abs(int(round((float(pair[1]["occurrence_start"]) - float(pair[0]["occurrence_start"])) / 86400.0)))
                ans_str = f"{days} days"
                cited_ids = [r["id"] for r in pair]
                cited_turns = sorted({int(t) for r in pair for t in (r.get("source_turn_ids") or ())})
                return {
                    **bundle,
                    "answer": ans_str,
                    "response": ans_str,
                    "rounds_used": 2,
                    "cited_memory_ids": cited_ids,
                    "cited_turn_ids": cited_turns,
                    "temporal_chain": pair,
                    "claims": [{"text": ans_str, "evidence_ids": [f"fact:{i}" for i in cited_ids]}],
                    "abstained": False,
                    "partial": False,
                }
        ans = self._select_grounded_answer(
            query,
            bundle,
            task_id=task_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            stage_provisional=True,
        )
        cited_mids = [
            eid.removeprefix("fact:")
            for c in ans.get("claims") or ()
            for eid in c.get("evidence_ids") or ()
        ]
        return {
            **ans,
            "answer": ans.get("response", ""),
            "rounds_used": 1,
            "cited_memory_ids": cited_mids,
            "partial": bool(ans.get("answered_facets")) and bool(ans.get("unanswered_facets")),
        }

    # ---- Host Tools & Legacy Diagnostic Stubs ----

    def as_tools(self, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> MemoryTools:
        return MemoryTools(self, user_id, agent_id, session_id)

    def dispatch_tool(self, name: str, arguments: dict[str, Any], *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None, tool_call_id: str | None = None):
        return MemoryTools(self, user_id, agent_id, session_id).dispatch_tool(name, arguments, tool_call_id=tool_call_id)

    def timeline_stats(self) -> dict[str, int]:
        return {"events": self._timeline_events, "nodes": 0}

    def render(self, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> str:
        rows = self.store.snapshot(scope=(user_id, agent_id, session_id), include_superseded=False)
        normal = [r["plain"] for r in rows if not r.get("is_constraint")]
        constraints = [r["plain"] for r in rows if r.get("is_constraint")]
        sections = []
        if normal:
            sections.append("\n".join(normal))
        if constraints:
            sections.append("# 健康禁忌\n" + "\n".join(constraints))
        return "\n\n".join(sections)
