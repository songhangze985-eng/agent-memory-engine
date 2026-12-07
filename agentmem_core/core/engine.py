"""UnifiedMemoryEngine: universal single core driven by declarative MemoryProfile & ScopeChain."""
from __future__ import annotations

from contextlib import nullcontext
import time
from pathlib import Path
from typing import Any, Callable, Literal

from agentmem_core.core.ambient import AmbientPlanner, enforce_llm_budget
from agentmem_core.core.answer import unified_answer, unified_reflect
from agentmem_core.core.assemble import unified_assemble
from agentmem_core.core.calc import deterministic_calculate
from agentmem_core.core.code_anchors import CodeAnchor, CodeAnchorManager
from agentmem_core.core.consolidate import rebuild_from_episodes, run_consolidation
from agentmem_core.core.episodes import EpisodeLog
from agentmem_core.core.facts import UnifiedFactLedger
from agentmem_core.core.ingest import ingest_conversational_turn, ingest_procedural_rule
from agentmem_core.core.plan import QueryPlan, RecallConfig, build_query_plan
from agentmem_core.core.profiles import MemoryProfile, load_profile
from agentmem_core.core.recall import unified_recall
from agentmem_core.core.scopes import ScopeChain, resolve_write_scope
from agentmem_core.core.signals import AgentEvent, SignalExtractor
from agentmem_core.core.supersede import SlotSupersedeTracker
from agentmem_core.foresight import interval
from agentmem_core.llm import MockLLMClient
from agentmem_core.reranker import CalibratedLocalReranker
from agentmem_core.storage.base import RecallFilter
from agentmem_core.storage.raw_first import open_raw_first_store
from agentmem_core.views.profile import ProfileView
from agentmem_core.views.vfs import VFSView


class ProfileBinding:
    """Lightweight handle binding a declarative MemoryProfile + ScopeChain to a shared UnifiedMemoryEngine.

    Enables a single agent to mount multiple profiles (e.g. ``conversational`` + ``coding``)
    simultaneously on one core without write-routing or retrieval-routing interference.
    """

    def __init__(
        self,
        engine: "UnifiedMemoryEngine",
        profile: str | Path | MemoryProfile,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | None = None,
    ):
        self.engine = engine
        self.profile = load_profile(profile)
        self.user_id = user_id
        self.agent_id = agent_id
        self.session_id = session_id
        self.repo_id = repo_id
        self.project_id = project_id
        self.scope_chain = ScopeChain.coerce(scope_chain) or ScopeChain.build(
            hierarchy=self.profile.scope_hierarchy,
            user_id=user_id,
            session_id=session_id,
            repo_id=repo_id,
            project_id=project_id,
        )

    def default_write_scope(self, explicit: str | None = None) -> str:
        return resolve_write_scope(
            explicit_scope_key=explicit,
            default_level=self.profile.default_write_scope_level,
            user_id=self.user_id,
            session_id=self.session_id,
            repo_id=self.repo_id,
            project_id=self.project_id,
        )

    def ingest_turn(self, text: str, *, scope_key: str | None = None, **kwargs: Any) -> dict:
        eff_scope = self.default_write_scope(scope_key)
        return self.engine.ingest_turn(
            text,
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=kwargs.pop("session_id", None) or self.session_id or "default",
            scope_key=eff_scope,
            profile=self.profile,
            **kwargs,
        )

    def ingest_rule(self, path: str, *, scope_key: str | None = None, **kwargs: Any) -> dict:
        eff_scope = self.default_write_scope(scope_key)
        return self.engine.ingest_rule(
            path,
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=kwargs.pop("session_id", None) or self.session_id or "default",
            scope_key=eff_scope,
            profile=self.profile,
            **kwargs,
        )

    def recall(self, query: str, **kwargs: Any) -> dict:
        return self.engine.recall(
            query,
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=kwargs.pop("session_id", None),
            scope_chain=kwargs.pop("scope_chain", None) or self.scope_chain,
            profile=self.profile,
            **kwargs,
        )

    def build_context(self, query: str, **kwargs: Any) -> dict:
        return self.engine.build_context(
            query,
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=kwargs.pop("session_id", None),
            scope_chain=kwargs.pop("scope_chain", None) or self.scope_chain,
            profile=self.profile,
            **kwargs,
        )

    def answer(self, query: str, **kwargs: Any) -> dict:
        return self.engine.answer(
            query,
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=kwargs.pop("session_id", None),
            scope_chain=kwargs.pop("scope_chain", None) or self.scope_chain,
            profile=self.profile,
            **kwargs,
        )

    def read_note(self, path: str) -> dict | None:
        return self.engine.read_note(
            path,
            user_id=self.user_id,
            agent_id=self.agent_id,
            scope_chain=self.scope_chain,
        )

    def tree_outline(self, dir_path: str = "/") -> str:
        return self.engine.tree_outline(
            dir_path,
            user_id=self.user_id,
            agent_id=self.agent_id,
            scope_chain=self.scope_chain,
            include_stale=self.profile.stale_policy != "exclude",
        )

    def ambient_context(self, query: str = "", **kwargs: Any) -> dict:
        return self.engine.ambient_context(
            query,
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=kwargs.pop("session_id", None) or self.session_id,
            scope_chain=kwargs.pop("scope_chain", None) or self.scope_chain,
            profile=self.profile,
            **kwargs,
        )

    def ingest_event(self, event: AgentEvent | dict[str, Any], *, scope_key: str | None = None, **kwargs: Any) -> dict:
        eff_scope = self.default_write_scope(scope_key)
        return self.engine.ingest_event(
            event,
            user_id=self.user_id,
            agent_id=self.agent_id,
            session_id=kwargs.pop("session_id", None) or self.session_id or "default",
            scope_key=eff_scope,
            repo_id=self.repo_id,
            project_id=self.project_id,
            profile=self.profile,
            **kwargs,
        )

    def verify_anchors(self, **kwargs: Any) -> dict:
        return self.engine.verify_anchors(
            user_id=self.user_id,
            agent_id=self.agent_id,
            scope_chain=kwargs.pop("scope_chain", None) or self.scope_chain,
            **kwargs,
        )


class UnifiedMemoryEngine:
    """Universal single-core Raw-First memory engine parameterized by declarative MemoryProfile & ScopeChain.

    Architecture (EXACTLY 6 core tables via ``RawFirstStore``):
      1. ``raw_turns``         — verbatim conversational log + lightweight slot supersede & metadata
      2. ``memory_rules``      — high-signal procedural rules, distilled beliefs & inline rollback snapshots
      3. ``memory_fts``        — single unified FTS5 lexical index covering ``raw_turns`` and ``memory_rules``
      4. ``memory_vectors``    — single unified vector index covering ``raw_turns`` and ``memory_rules``
      5. ``exact_identifiers`` — deterministic exact code symbols, 8-type versions & entity keys
      6. ``fact_code_anchors`` — C1 fact-to-code anchors for drift/staleness detection
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        db_url: str | None = None,
        transcript_dir: str | Path | None = None,
        transcript_store=None,
        llm=None,
        vector=None,
        reranker=None,
        clock: Callable[[], float] | None = None,
        config: RecallConfig | None = None,
        profile: str | Path | MemoryProfile | None = None,
        calculator=None,
        redact_secrets: bool = True,
        token_counter=None,
        **engine_kwargs,
    ):
        self.default_profile = load_profile(profile)
        self.config = config or self.default_profile.recall
        self.redact_secrets = bool(redact_secrets)
        self.token_counter = token_counter
        self.calculator = calculator if calculator is not None else (
            deterministic_calculate if self.config.enable_deterministic_calc else None
        )
        self.store = open_raw_first_store(db_url or db_path, embedder=vector)
        self.llm = llm if llm is not None else MockLLMClient()
        self.reranker = reranker if reranker is not None else CalibratedLocalReranker()
        self._clock = clock or time.time
        self._now = self._clock
        self.enable_casual_bypass = bool(engine_kwargs.get("enable_casual_bypass", True))
        self._engine = self
        self.episodes = EpisodeLog(
            self.store,
            db_url=db_url or db_path,
            transcript_dir=transcript_dir,
            transcript_store=transcript_store,
        )
        self.ledger = UnifiedFactLedger(self.store)
        self.anchors = CodeAnchorManager(self.store, self.ledger)
        self.supersede = SlotSupersedeTracker(self.store)
        self.vfs = VFSView(self, self.ledger)
        self.profile = ProfileView(self.store, self.ledger)
        self.profile_view = self.profile
        self.signals = SignalExtractor(self)
        self.ambient_planner = AmbientPlanner(self)

    def health_check(self) -> dict[str, Any]:
        return self.store.health_check()

    def close(self) -> None:
        try:
            self.episodes.close()
        finally:
            self.store.close()

    def bind_profile(
        self,
        profile: str | Path | MemoryProfile,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | None = None,
    ) -> ProfileBinding:
        """Bind a declarative profile and scope chain to this shared core instance."""
        return ProfileBinding(
            self,
            profile,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            repo_id=repo_id,
            project_id=project_id,
            scope_chain=scope_chain,
        )

    def _resolve_profile(self, profile: str | Path | MemoryProfile | None) -> MemoryProfile:
        return self.default_profile if profile is None else load_profile(profile)

    def _resolve_scope_chain(
        self,
        spec: MemoryProfile,
        *,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | str | None = None,
        user_id: str = "default",
        session_id: str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
    ) -> ScopeChain | None:
        explicit = ScopeChain.coerce(scope_chain)
        if explicit is not None:
            return explicit
        if repo_id is not None or project_id is not None:
            return ScopeChain.build(
                hierarchy=spec.scope_hierarchy,
                user_id=user_id,
                session_id=session_id,
                repo_id=repo_id,
                project_id=project_id,
            )
        return None

    def episode_indexed_turn_ids(self, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> list[int]:
        return self.episodes.indexed_turn_ids(user_id=user_id, agent_id=agent_id, session_id=session_id)

    # ---- Cross-Agent Sharing & First-Time Consent Protocol ----

    @staticmethod
    def _sharing_scope_tag(repo_id: str | None) -> str:
        clean = str(repo_id or "").strip()
        return f"repo:{clean}" if clean else "workspace"

    def set_agent_sharing(
        self,
        mode: Literal["share", "isolate"],
        *,
        user_id: str = "default",
        agent_id: str = "default",
        repo_id: str | None = None,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Persist cross-agent memory sharing decision ('share' or 'isolate') in ``runtime_state``."""
        norm_mode = str(mode or "").strip().casefold()
        if norm_mode not in {"share", "isolate"}:
            raise ValueError(f"sharing mode must be 'share' or 'isolate', got {mode!r}")
        now = self._now() if timestamp is None else float(timestamp)
        scope_tag = self._sharing_scope_tag(repo_id)
        self.store.set_runtime_state(
            "agent_sharing",
            scope_tag,
            {"mode": norm_mode, "agent_id": agent_id, "repo_id": repo_id or ""},
            user_id=user_id,
            agent_id=agent_id,
            scope_key=scope_tag,
            now=now,
        )
        return self.check_cross_agent_sharing(user_id=user_id, agent_id=agent_id, repo_id=repo_id)

    def check_cross_agent_sharing(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        repo_id: str | None = None,
    ) -> dict[str, Any]:
        """Inspect whether ``agent_id`` should prompt before sharing memories created by other agents."""
        scope_tag = self._sharing_scope_tag(repo_id)
        own = self.store.get_runtime_state(
            "agent_sharing",
            scope_tag,
            user_id=user_id,
            agent_id=agent_id,
            scope_key=scope_tag,
        )
        if own is None and scope_tag != "workspace":
            own = self.store.get_runtime_state(
                "agent_sharing",
                "workspace",
                user_id=user_id,
                agent_id=agent_id,
                scope_key="workspace",
            )

        all_agents = self.store.distinct_agents_for_user(user_id)
        policies = self.store.list_runtime_state("agent_sharing", user_id=user_id)
        isolated_agents: set[str] = set()
        shared_agents: set[str] = set()
        for row in policies:
            if row["scope_key"] not in {scope_tag, "workspace"}:
                continue
            m = str((row.get("payload") or {}).get("mode") or "")
            if m == "isolate":
                isolated_agents.add(str(row["agent_id"]))
            elif m == "share":
                shared_agents.add(str(row["agent_id"]))

        shareable_others = sorted(a for a in all_agents if a != agent_id and a not in isolated_agents)

        if own is not None:
            mode = str(own.get("mode") or "isolate")
            if mode == "share":
                visible = sorted({agent_id, *shareable_others, *(a for a in shared_agents if a not in isolated_agents)})
                return {
                    "mode": "share",
                    "needs_confirmation": False,
                    "current_agent": agent_id,
                    "existing_agents": shareable_others,
                    "visible_agents": visible,
                    "repo_scope": scope_tag,
                }
            return {
                "mode": "isolate",
                "needs_confirmation": False,
                "current_agent": agent_id,
                "existing_agents": shareable_others,
                "visible_agents": [agent_id],
                "repo_scope": scope_tag,
            }

        if shareable_others:
            others_str = ", ".join(shareable_others)
            return {
                "mode": "prompt_required",
                "needs_confirmation": True,
                "current_agent": agent_id,
                "existing_agents": shareable_others,
                "visible_agents": [agent_id],
                "repo_scope": scope_tag,
                "prompt": (
                    f"检测到当前记忆库已有来自 [{others_str}] 的记忆。"
                    f"是否允许 {agent_id} 共享这些其他 agent 处获得的记忆？"
                    f"（请确认 mode='share' 共享，或 mode='isolate' 按 agent_id 分离）"
                ),
            }
        return {
            "mode": "single_agent",
            "needs_confirmation": False,
            "current_agent": agent_id,
            "existing_agents": [],
            "visible_agents": [agent_id],
            "repo_scope": scope_tag,
        }

    def resolve_read_agent_ids(
        self,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        repo_id: str | None = None,
    ) -> str | tuple[str, ...]:
        """Resolve authorized read ``agent_id`` set honoring cross-agent sharing policy."""
        info = self.check_cross_agent_sharing(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        visible = info.get("visible_agents") or [agent_id]
        if len(visible) == 1:
            return visible[0]
        return tuple(visible)

    # ---- Dual Ingest Tracks ----

    def ingest_turn(
        self,
        text: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        scope_key: str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        override_key: str = "",
        profile: str | Path | MemoryProfile | None = None,
        role: str = "user",
        timestamp: float | None = None,
        event_time: float | None = None,
        mention_time: float | str | None = None,
        speaker: str | None = None,
        idempotency_key: str | None = None,
        ttl_seconds: float | None = None,
        expires_at: float | str | None = None,
        valid_from: float | str | None = None,
        anchors: list[CodeAnchor | dict[str, Any] | str] | tuple[CodeAnchor | dict[str, Any] | str, ...] = (),
        repo_root: str | Path | None = None,
        metadata: dict | None = None,
        redact_secrets: bool | None = None,
        precomputed_vector=None,
    ) -> dict:
        """Conversational ingest track (NO salience gate — maximizes conversational recall)."""
        sharing = self.check_cross_agent_sharing(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        spec = self._resolve_profile(profile)
        eff_scope = resolve_write_scope(
            explicit_scope_key=scope_key,
            default_level=spec.default_write_scope_level,
            user_id=user_id,
            session_id=session_id,
            repo_id=repo_id,
            project_id=project_id,
        )
        res = ingest_conversational_turn(
            self._engine,
            self.episodes,
            self.ledger,
            text,
            supersede=self.supersede if self.config.enable_slot_supersede else None,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            scope_key=eff_scope,
            override_key=override_key,
            role=role,
            timestamp=timestamp,
            event_time=event_time,
            mention_time=mention_time,
            speaker=speaker,
            idempotency_key=idempotency_key,
            ttl_seconds=ttl_seconds,
            expires_at=expires_at,
            valid_from=valid_from,
            metadata=metadata,
            redact_secrets=redact_secrets,
            precomputed_vector=precomputed_vector,
        )
        attached_anchors: list[dict] = []
        if anchors and not res.get("deduplicated"):
            for op in res.get("operations", ()):
                fid = op.get("line_id")
                if fid:
                    attached_anchors.extend(
                        self.anchors.attach(
                            fid,
                            anchors,
                            user_id=user_id,
                            agent_id=agent_id,
                            scope_key=eff_scope,
                            repo_root=repo_root,
                            timestamp=timestamp,
                        )
                    )
        if attached_anchors:
            res = {**res, "anchors": attached_anchors}
        if sharing.get("needs_confirmation"):
            res = {**res, "cross_agent_sharing": sharing}
        return res

    def retain(self, text: str, **kwargs) -> dict:
        """Alias for conversational ``ingest_turn``."""
        return self.ingest_turn(text, **kwargs)

    def ingest_rule(
        self,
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
        repo_id: str | None = None,
        project_id: str | None = None,
        override_key: str = "",
        profile: str | Path | MemoryProfile | None = None,
        confidence_score: float = 0.85,
        verification_status: str = "verified",
        salience_tag: str = "core_rule",
        always_active: bool = False,
        visible_in_context: bool = False,
        reusable_pattern: bool = True,
        future_pitfall_risk: bool = True,
        source_turn_ids: list[int] | tuple[int, ...] = (),
        source_transcript_ids: list[str] | tuple[str, ...] = (),
        anchors: list[CodeAnchor | dict[str, Any] | str] | tuple[CodeAnchor | dict[str, Any] | str, ...] = (),
        repo_root: str | Path | None = None,
        expected_version: int | None = None,
        batch_id: str | None = None,
        timestamp: float | None = None,
        redact_secrets: bool | None = None,
    ) -> dict:
        """Procedural rule track (3-question salience gate + state machine + optimistic lock -> unified kind='rule')."""
        sharing = self.check_cross_agent_sharing(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        spec = self._resolve_profile(profile)
        eff_scope = resolve_write_scope(
            explicit_scope_key=scope_key,
            default_level=spec.default_write_scope_level,
            user_id=user_id,
            session_id=session_id,
            repo_id=repo_id,
            project_id=project_id,
        )
        res = ingest_procedural_rule(
            self._engine,
            self.episodes,
            self.ledger,
            path,
            title=title,
            trigger_condition=trigger_condition,
            action=action,
            verification_result=verification_result,
            notes=notes,
            index_summary=index_summary,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            scope_key=eff_scope,
            override_key=override_key,
            confidence_score=confidence_score,
            verification_status=verification_status,
            salience_tag=salience_tag,
            always_active=always_active,
            visible_in_context=visible_in_context,
            reusable_pattern=reusable_pattern,
            future_pitfall_risk=future_pitfall_risk,
            source_turn_ids=source_turn_ids,
            source_transcript_ids=source_transcript_ids,
            expected_version=expected_version,
            batch_id=batch_id,
            timestamp=timestamp,
            redact_secrets=redact_secrets,
        )
        if anchors and res.get("accepted") and res.get("fact_id"):
            attached = self.anchors.attach(
                res["fact_id"],
                anchors,
                user_id=user_id,
                agent_id=agent_id,
                scope_key=eff_scope,
                repo_root=repo_root,
                timestamp=timestamp,
            )
            res = {**res, "anchors": attached}
        else:
            res.setdefault("anchors", [])
        if sharing.get("needs_confirmation"):
            res = {**res, "cross_agent_sharing": sharing}
        return res

    write_rule = ingest_rule

    # ---- C1 Anchors, C2 Signal Ingest & C3 Ambient Path ----

    def verify_anchors(
        self,
        *,
        repo_root: str | Path | None = None,
        changed_files: list[str] | tuple[str, ...] | set[str] | None = None,
        file_contents: dict[str, str] | None = None,
        user_id: str = "default",
        agent_id: str = "default",
        repo_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | str | None = None,
        fact_id: str | None = None,
        timestamp: float | None = None,
        all_agents: bool = False,
    ) -> dict:
        """C1: Verify code anchors against workspace or changed files and mark drifted facts ``stale``."""
        if all_agents:
            seen = list(dict.fromkeys([agent_id, *self.store.distinct_agents_for_user(user_id)]))
            read_agents: str | tuple[str, ...] = tuple(seen) if len(seen) > 1 else seen[0]
        else:
            read_agents = self.resolve_read_agent_ids(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        return self.anchors.verify_anchors(
            repo_root=repo_root,
            changed_files=changed_files,
            file_contents=file_contents,
            user_id=user_id,
            agent_id=read_agents,
            scope_chain=ScopeChain.coerce(scope_chain),
            fact_id=fact_id,
            timestamp=timestamp,
        )

    def ingest_event(
        self,
        event: AgentEvent | dict[str, Any],
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        scope_key: str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        repo_root: str | Path | None = None,
        profile: str | Path | MemoryProfile | None = None,
    ) -> dict:
        """C2: Process a runtime event (fail->pass, user correction, file edit) under G4 write cost caps."""
        return self.signals.process_event(
            event,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            scope_key=scope_key,
            repo_id=repo_id,
            project_id=project_id,
            repo_root=repo_root,
            profile=profile,
        )

    def ambient_context(
        self,
        query: str = "",
        *,
        active_files: list[str] | tuple[str, ...] = (),
        active_symbols: list[str] | tuple[str, ...] = (),
        error_text: str = "",
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        profile: str | Path | MemoryProfile | None = None,
        token_budget: int | None = None,
        top_k: int | None = None,
        min_overlap_ratio: float = 0.25,
    ) -> dict:
        """C3 & G4: Zero-LLM millisecond ambient retrieval & context assembly."""
        sharing = self.check_cross_agent_sharing(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        read_agents = self.resolve_read_agent_ids(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        res = self.ambient_planner.plan_and_assemble(
            query,
            active_files=active_files,
            active_symbols=active_symbols,
            error_text=error_text,
            user_id=user_id,
            agent_id=read_agents,
            session_id=session_id,
            scope_chain=scope_chain,
            repo_id=repo_id,
            project_id=project_id,
            profile=profile,
            token_budget=token_budget,
            top_k=top_k,
            min_overlap_ratio=min_overlap_ratio,
        )
        if sharing.get("needs_confirmation"):
            res = {**res, "cross_agent_sharing": sharing}
        return res

    # ---- Derived VFS View Shortcuts ----

    def read_note(
        self,
        path: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        repo_id: str | None = None,
        scope_key: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | None = None,
    ) -> dict | None:
        read_agents = self.resolve_read_agent_ids(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        return self.vfs.read_note(
            path,
            user_id=user_id,
            agent_id=read_agents,
            scope_key=scope_key,
            scope_chain=ScopeChain.coerce(scope_chain),
        )

    def tree_outline(
        self,
        dir_path: str = "/",
        *,
        user_id: str = "default",
        agent_id: str = "default",
        repo_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | None = None,
        include_stale: bool = True,
    ) -> str:
        read_agents = self.resolve_read_agent_ids(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        return self.vfs.tree_outline(
            dir_path,
            user_id=user_id,
            agent_id=read_agents,
            scope_chain=ScopeChain.coerce(scope_chain),
            include_stale=include_stale,
        )

    def compact_directory(self, dir_path: str, *, user_id: str = "default", agent_id: str = "default", timestamp: float | None = None) -> dict:
        return self.vfs.compact_directory(dir_path, user_id=user_id, agent_id=agent_id, timestamp=timestamp)

    def rollback(self, *, user_id: str = "default", agent_id: str = "default", path: str | None = None, snapshot_id: str | None = None, batch_id: str | None = None) -> dict:
        return self.vfs.rollback(user_id=user_id, agent_id=agent_id, path=path, snapshot_id=snapshot_id, batch_id=batch_id)

    # ---- Unified Recall, Assemble, Answer, Reflect ----

    def plan(
        self,
        query: str,
        *,
        reference_time: float | None = None,
        config: RecallConfig | None = None,
        profile: str | Path | MemoryProfile | None = None,
    ) -> QueryPlan:
        spec = self._resolve_profile(profile)
        cfg = spec.to_recall_config(config or self.config)
        return build_query_plan(query, reference_time=reference_time, config=cfg)

    def recall(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        profile: str | Path | MemoryProfile | None = None,
        reference_time: float | None = None,
        mode: str = "reconstructive",
        token_budget: int = 2048,
        top_k: int | None = None,
        packing_mode: str | None = None,
        include_cold: bool = False,
        filters: RecallFilter | None = None,
        config: RecallConfig | None = None,
        _trace: list[dict] | None = None,
    ) -> dict:
        spec = self._resolve_profile(profile)
        cfg = spec.to_recall_config(config or self.config)
        eff_chain = self._resolve_scope_chain(
            spec,
            scope_chain=scope_chain,
            user_id=user_id,
            session_id=session_id,
            repo_id=repo_id,
            project_id=project_id,
        )
        read_agents = self.resolve_read_agent_ids(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        embedder = getattr(self.store, "embedder", None)
        cache_ctx = embedder.cache_query_encodings() if hasattr(embedder, "cache_query_encodings") else nullcontext()
        with cache_ctx:
            return unified_recall(
                self._engine,
                self.episodes,
                self.ledger,
                query,
                supersede=self.supersede,
                user_id=user_id,
                agent_id=read_agents,
                session_id=session_id,
                scope_chain=eff_chain,
                reference_time=reference_time,
                mode=mode,
                token_budget=token_budget,
                top_k=top_k,
                packing_mode=packing_mode,
                include_cold=include_cold,
                filters=filters,
                config=cfg,
                _trace=_trace,
            )

    def build_context(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        reference_time: float | None = None,
        mode: str = "reconstructive",
        token_budget: int | None = None,
        top_k: int | None = None,
        packing_mode: str | None = None,
        include_cold: bool = False,
        filters: RecallFilter | None = None,
        disclosure: Literal["full", "progressive"] | None = None,
        profile: str | Path | MemoryProfile | None = None,
        drilldown_top_n: int = 2,
        drilldown_window: int = 0,
        config: RecallConfig | None = None,
        token_counter=None,
        _trace: list[dict] | None = None,
    ) -> dict:
        spec = self._resolve_profile(profile)
        cfg = spec.to_recall_config(config or self.config)
        eff_budget = spec.default_token_budget if token_budget is None else int(token_budget)
        eff_disclosure = disclosure or (config.disclosure if config is not None else spec.disclosure)
        eff_chain = self._resolve_scope_chain(
            spec,
            scope_chain=scope_chain,
            user_id=user_id,
            session_id=session_id,
            repo_id=repo_id,
            project_id=project_id,
        )
        recall_result = self.recall(
            query,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            scope_chain=eff_chain,
            profile=spec,
            reference_time=reference_time,
            mode=mode,
            token_budget=eff_budget,
            top_k=top_k,
            packing_mode=packing_mode,
            include_cold=include_cold,
            filters=filters,
            config=cfg,
            _trace=_trace,
        )
        read_agents = self.resolve_read_agent_ids(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        return unified_assemble(
            self.store,
            self.ledger,
            self.vfs,
            self.profile,
            recall_result,
            supersede=self.supersede,
            query=query,
            user_id=user_id,
            agent_id=read_agents,
            session_id=session_id,
            scope_chain=eff_chain,
            token_budget=eff_budget,
            drilldown_top_n=drilldown_top_n,
            drilldown_window=drilldown_window,
            disclosure=eff_disclosure,
            profile=spec,
            token_counter=self.token_counter if token_counter is None else token_counter,
        )

    def _answer_from_context(self, query: str, bundle: dict) -> dict:
        return unified_answer(self._engine, query, bundle, calculator=self.calculator)

    def answer(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str | None = None,
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        reference_time: float | None = None,
        token_budget: int = 2048,
        mode: str = "reconstructive",
        disclosure: Literal["full", "progressive"] = "full",
        profile: str | Path | MemoryProfile | None = None,
    ) -> dict:
        spec = self._resolve_profile(profile)
        with enforce_llm_budget(self, max_calls=spec.max_question_llm_calls, path_name="question") as guard:
            bundle = self.build_context(
                query,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                scope_chain=scope_chain,
                repo_id=repo_id,
                project_id=project_id,
                reference_time=reference_time,
                token_budget=token_budget,
                mode=mode,
                disclosure=disclosure,
                profile=spec,
            )
            res = self._answer_from_context(query, bundle)
            return {**res, "llm_calls": guard.calls, "llm_budget": spec.max_question_llm_calls}

    def reflect(
        self,
        query: str,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        scope_chain: ScopeChain | list[str] | tuple[str, ...] | str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        profile: str | Path | MemoryProfile | None = None,
        reference_time: float | None = None,
        token_budget: int = 2048,
    ) -> dict:
        spec = self._resolve_profile(profile)
        with enforce_llm_budget(self, max_calls=spec.max_question_llm_calls, path_name="question") as guard:
            bundle = self.build_context(
                query,
                user_id=user_id,
                agent_id=agent_id,
                session_id=None,
                scope_chain=scope_chain,
                repo_id=repo_id,
                project_id=project_id,
                profile=spec,
                reference_time=reference_time,
                token_budget=token_budget,
            )
            res = unified_reflect(
                self._engine,
                self.episodes,
                self.ledger,
                query,
                bundle,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                timestamp=reference_time,
            )
            return {**res, "llm_calls": guard.calls, "llm_budget": spec.max_question_llm_calls}

    def remember(
        self,
        content: str,
        *,
        memory_type: str = "fact",
        epistemic_scope: str | None = None,
        source_turn_ids: list[int] | tuple[int, ...] = (),
        trigger: str = "",
        is_constraint: bool = False,
        confidence: float = 1.0,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        scope_key: str | None = None,
        timestamp: float | None = None,
        valid_from: float | str | None = None,
        expires_at: float | str | None = None,
        ttl_seconds: float | None = None,
        **_ignored,
    ) -> str:
        """Direct structured-entry write onto ``memory_rules`` (used by /v1/retain & tool shims)."""
        now = self._now() if timestamp is None else float(timestamp)
        vf, exp = interval(content, now, ttl_seconds=ttl_seconds, expires_at=expires_at, valid_from=valid_from)
        eff_ep = epistemic_scope or ("procedural" if memory_type == "procedural" else "world")
        kind = "rule" if memory_type == "procedural" else ("belief" if eff_ep == "opinion" else "experience" if eff_ep == "experience" else "world")
        with self.store.transaction():
            row = self.store.insert_rule(
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                kind=kind,
                memory_type=memory_type,
                epistemic_scope=eff_ep,
                scope_key=scope_key or (f"user:{user_id}" if user_id else "global"),
                plain=content.strip(),
                index_summary=content.strip()[:50],
                trigger_text=trigger.strip(),
                confidence=float(confidence),
                source_turn_ids=list(source_turn_ids),
                timestamp=now,
                valid_from=vf,
                expires_at=exp,
                is_constraint=is_constraint,
            )
        return row["id"]

    # ---- Maintenance & Lifecycle ----

    def consolidate(self, *, user_id: str = "default", agent_id: str = "default", min_new_facts: int = 8, force: bool = False, timestamp: float | None = None) -> dict:
        return run_consolidation(
            self,
            self.episodes,
            self.ledger,
            user_id=user_id,
            agent_id=agent_id,
            min_new_facts=min_new_facts,
            force=force,
            timestamp=timestamp,
        )

    def maintain(self, *, user_id: str = "default", agent_id: str = "default", min_new_facts: int = 8, force: bool = False, archive: bool = True, timestamp: float | None = None) -> dict:
        cons = self.consolidate(user_id=user_id, agent_id=agent_id, min_new_facts=min_new_facts, force=force, timestamp=timestamp)
        archived = self.archive_cold(user_id=user_id, agent_id=agent_id) if archive else {"archived_turns": 0}
        return {"consolidation": cons, "archived": archived}

    def archive_cold(self, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None, before_ts: float | None = None) -> dict:
        """Explicitly export raw turns to the ``.jsonl.gz`` cold archive (off the hot write path)."""
        return self.episodes.archive_cold(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            before_ts=before_ts,
        )

    def rebuild_from_episodes(self, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> dict:
        return rebuild_from_episodes(self, user_id=user_id, agent_id=agent_id, session_id=session_id)

    def _delete_rule_indexes(self, rule_id: str) -> None:
        self.store.delete_fts(rule_id)
        self.store.delete_vector(rule_id)
        self.store.conn.execute("DELETE FROM exact_identifiers WHERE memory_id=?", (rule_id,))
        self.store.conn.execute("DELETE FROM fact_code_anchors WHERE fact_id=?", (rule_id,))

    def _cascade_delete_derived_rules(self, turn_id: int, *, user_id: str, agent_id: str, hard: bool) -> int:
        """Cascade turn deletion to any derived beliefs/rules owned by the same tenant."""
        derived_map = self.store.facts_for_turn_ids(
            [turn_id],
            user_id=user_id,
            agent_id=agent_id,
            include_superseded=True,
        )
        affected = 0
        for rid in derived_map.get(turn_id, ()):
            if hard:
                cur = self.store.conn.execute(
                    "DELETE FROM memory_rules WHERE id=? AND user_id=? AND agent_id=?",
                    (rid, user_id, agent_id),
                )
            else:
                cur = self.store.conn.execute(
                    """UPDATE memory_rules
                       SET status='deleted', vfs_path=NULL, parent_path=NULL,
                           staleness_status='stale', stale_reason='source_turn_forgotten', is_stale=1
                       WHERE id=? AND user_id=? AND agent_id=? AND status!='deleted'""",
                    (rid, user_id, agent_id),
                )
            if cur.rowcount > 0:
                self._delete_rule_indexes(rid)
                affected += 1
        return affected

    def forget(
        self,
        target=None,
        *,
        query: str | None = None,
        hard: bool = False,
        user_id: str = "default",
        agent_id: str = "default",
        limit: int = 200,
    ) -> bool:
        removed = False
        with self.store.transaction():
            if isinstance(target, str) and target.startswith("turn:") and target.split(":", 1)[1].isdigit():
                tid = int(target.split(":", 1)[1])
                if hard:
                    cur = self.store.conn.execute(
                        "DELETE FROM raw_turns WHERE turn_id=? AND user_id=? AND agent_id=?",
                        (tid, user_id, agent_id),
                    )
                else:
                    cur = self.store.conn.execute(
                        "UPDATE raw_turns SET status='deleted' WHERE turn_id=? AND user_id=? AND agent_id=? AND status!='deleted'",
                        (tid, user_id, agent_id),
                    )
                if cur.rowcount > 0:
                    self.store.delete_fts(target)
                    self.store.delete_vector(target)
                    self.store.conn.execute("DELETE FROM exact_identifiers WHERE memory_id=?", (target,))
                    self.store.conn.execute("DELETE FROM fact_code_anchors WHERE fact_id=?", (target,))
                    self._cascade_delete_derived_rules(tid, user_id=user_id, agent_id=agent_id, hard=hard)
                    removed = True
            elif isinstance(target, str) and target:
                if hard:
                    cur = self.store.conn.execute(
                        "DELETE FROM memory_rules WHERE id=? AND user_id=? AND agent_id=?",
                        (target, user_id, agent_id),
                    )
                else:
                    cur = self.store.conn.execute(
                        "UPDATE memory_rules SET status='deleted', vfs_path=NULL, parent_path=NULL WHERE id=? AND user_id=? AND agent_id=? AND status!='deleted'",
                        (target, user_id, agent_id),
                    )
                if cur.rowcount > 0:
                    self._delete_rule_indexes(target)
                    removed = True

            if query:
                eff_lim = max(1, int(limit))
                turn_hits = self.episodes.search_fts(query, user_id=user_id, agent_id=agent_id, top_n=eff_lim)
                for h in turn_hits:
                    tid = int(h["turn_id"])
                    doc_id = f"turn:{tid}"
                    if hard:
                        cur = self.store.conn.execute(
                            "DELETE FROM raw_turns WHERE turn_id=? AND user_id=? AND agent_id=?",
                            (tid, user_id, agent_id),
                        )
                    else:
                        cur = self.store.conn.execute(
                            "UPDATE raw_turns SET status='deleted' WHERE turn_id=? AND user_id=? AND agent_id=? AND status!='deleted'",
                            (tid, user_id, agent_id),
                        )
                    if cur.rowcount > 0:
                        self.store.delete_fts(doc_id)
                        self.store.delete_vector(doc_id)
                        self.store.conn.execute("DELETE FROM exact_identifiers WHERE memory_id=?", (doc_id,))
                        self.store.conn.execute("DELETE FROM fact_code_anchors WHERE fact_id=?", (doc_id,))
                        self._cascade_delete_derived_rules(tid, user_id=user_id, agent_id=agent_id, hard=hard)
                        removed = True
                rule_hits = self.store.search_rules_fts(query, user_id=user_id, agent_id=agent_id, top_n=eff_lim)
                for r in rule_hits:
                    rid = r["id"]
                    if hard:
                        cur = self.store.conn.execute(
                            "DELETE FROM memory_rules WHERE id=? AND user_id=? AND agent_id=?",
                            (rid, user_id, agent_id),
                        )
                    else:
                        cur = self.store.conn.execute(
                            "UPDATE memory_rules SET status='deleted', vfs_path=NULL, parent_path=NULL WHERE id=? AND user_id=? AND agent_id=? AND status!='deleted'",
                            (rid, user_id, agent_id),
                        )
                    if cur.rowcount > 0:
                        self._delete_rule_indexes(rid)
                        removed = True
        if removed:
            self.episodes.invalidate_vector_cache()
        return removed

    def drilldown(self, turn_ids: list[int], *, window: int = 1, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> list[dict]:
        return self.store.get_turn_window(turn_ids, window, user_id, agent_id, by_id=True, session_id=session_id)

    def history(self, entity_or_memory_id: str, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None) -> list[dict]:
        return self.store.memory_history(entity_or_memory_id, scope=(user_id, agent_id, session_id))

    def as_tools(self, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None):
        from agentmem_core.adapters.registry import UnifiedToolRegistry

        return UnifiedToolRegistry(self, user_id=user_id, agent_id=agent_id, session_id=session_id)

    def dispatch_tool(self, name: str, arguments: dict | str, *, user_id: str = "default", agent_id: str = "default", session_id: str | None = None):
        return self.as_tools(user_id=user_id, agent_id=agent_id, session_id=session_id).dispatch(name, arguments)
