"""Optional FastAPI transport for Retain, Recall and Reflect."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager, contextmanager
from threading import RLock, local
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from agentmem_core.auth import AuthenticationError, TenantAuthorizationError, TenantAuthorizer
from agentmem_core.chrono import parse_session_clock
from agentmem_core.engine import CognitiveMemoryEngine
from agentmem_core.storage.base import RecallFilter
from agentmem_core.tools import _timestamp
from agentmem_core.vfs import OptimisticLockError, VFSMemoryEngine


class Owner(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    user_id: str = Field(default="default", min_length=1)
    agent_id: str = Field(default="default", min_length=1)
    session_id: str | None = None

    def scope(self):
        return self.user_id, self.agent_id, self.session_id

    def owner(self):
        return dict(user_id=self.user_id, agent_id=self.agent_id)

    def session_owner(self):
        return {**self.owner(), "session_id": self.session_id or "default"}


class Turn(BaseModel):
    model_config = Owner.model_config
    text: str = Field(min_length=1)
    role: str = "user"
    timestamp: float | None = None
    event_time: float | None = None
    mention_time: float | str | None = None
    speaker: str | None = Field(default=None, min_length=1, max_length=128)


class Buffer(Owner, Turn):
    pass


class Retain(Owner):
    text: str | None = None
    buffered_turn_id: int | None = Field(default=None, gt=0)
    role: str = "user"
    timestamp: float | None = None
    event_time: float | None = None
    mention_time: float | str | None = None
    speaker: str | None = Field(default=None, min_length=1, max_length=128)
    turns: list[Turn] | None = Field(default=None, max_length=1000)
    epistemic_scope: str | None = None
    memory_type: Literal["fact", "procedural"] = "fact"
    confidence: float = Field(default=1, ge=0, le=1)
    trigger: str = ""
    is_constraint: bool = False
    zkeys: list[str] = Field(default_factory=list)
    source_turn_ids: list[int] = Field(default_factory=list)
    ttl_seconds: float | None = Field(default=None, gt=0)
    expires_at: float | str | None = None
    valid_from: float | str | None = None


class Recall(Owner):
    query: str = Field(min_length=1)
    timestamp: float | None = None
    mode: Literal["single_query", "reconstructive"] = "single_query"
    scopes: list[str] | None = None
    time_start: float | str | None = None
    time_end: float | str | None = None
    include_cold: bool = False
    top_k: int | None = Field(default=None, ge=1, le=100)
    reference_time: float | str | None = None
    packing_mode: Literal["token_budget", "top_k"] | None = None
    token_budget: int = Field(default=2048, ge=0, le=32768)
    assemble: bool = False
    task_id: str | None = None
    include_short_term: bool = True


class ReasonRequest(Owner):
    query: str = Field(min_length=1)
    task_id: str | None = None
    reference_time: float | str | None = None
    token_budget: int = Field(default=2048, ge=0, le=32768)
    timestamp: float | None = None


class Maintenance(Owner):
    force: bool = False
    min_new_facts: int = Field(default=8, ge=0)
    archive: bool = True
    timestamp: float | None = None


class TaskStart(Owner):
    goal: str = Field(min_length=1)
    task_id: str | None = None
    ttl_sec: float | None = Field(default=86400, gt=0)


class TaskCheckpoint(Owner):
    state_dict: dict


class WorkItem(Owner):
    content: str = Field(min_length=1)
    item_type: Literal["tool_evidence", "temp_fact", "provisional_claim", "open_question"]
    source_refs: list[int | str | dict] = Field(default_factory=list, max_length=64)


class Verification(Owner):
    status: Literal["tool_verified", "user_confirmed", "rejected"]
    verifier_ref: int | str | dict | None = None


class Drilldown(Owner):
    turn_ids: list[int] = Field(max_length=100)
    window: int = Field(default=1, ge=0, le=20)


class Dispatch(Owner):
    name: str
    arguments: dict
    tool_call_id: str | None = None


class VFSTranscript(Owner):
    text: str = Field(min_length=1)
    role: str = "user"
    timestamp: float | None = None
    speaker: str | None = Field(default=None, min_length=1, max_length=128)
    metadata: dict = Field(default_factory=dict)


class VFSWrite(Owner):
    path: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    summary: str = ""
    layer: Literal["L1", "L2", "L3"] = "L2"
    confidence_score: float = Field(default=0.7, ge=0, le=1)
    verification_status: Literal["unverified", "verified"] = "unverified"
    salience_tag: Literal["normal", "preference", "taboo", "core_rule", "warning"] = "normal"
    always_active: bool = False
    source_transcript_ids: list[str] = Field(default_factory=list, max_length=128)
    expected_version: int | None = Field(default=None, ge=0)


class VFSWriteRule(Owner):
    path: str = Field(min_length=1)
    title: str = Field(min_length=1)
    trigger_condition: str = Field(min_length=1)
    action: str = Field(min_length=1)
    verification_result: str = ""
    notes: str = ""
    index_summary: str = ""
    layer: Literal["L1", "L2", "L3"] = "L2"
    confidence_score: float = Field(default=0.85, ge=0, le=1)
    verification_status: Literal["unverified", "verified"] = "verified"
    salience_tag: Literal["normal", "preference", "taboo", "core_rule", "warning"] = "core_rule"
    always_active: bool = False
    visible_in_context: bool = False
    reusable_pattern: bool = True
    future_pitfall_risk: bool = True
    source_transcript_ids: list[str] = Field(default_factory=list, max_length=128)
    expected_version: int | None = Field(default=None, ge=0)


class VFSPath(Owner):
    path: str = Field(default="/", min_length=1)
    layer: Literal["L1", "L2", "L3"] | None = None


class VFSSearch(Owner):
    query: str = Field(min_length=1)
    path_prefix: str | None = None
    verified_only: bool = False
    salience_tags: list[Literal["normal", "preference", "taboo", "core_rule", "warning"]] | None = None
    reference_time: float | str | None = None
    top_k: int = Field(default=8, ge=1, le=50)


class VFSContext(Owner):
    query: str = Field(min_length=1)
    token_budget: int = Field(default=2048, ge=64, le=32768)
    path_prefix: str | None = None
    verified_only: bool = False
    reference_time: float | str | None = None
    disclosure: Literal["progressive", "full"] = "progressive"
    include_tree_outline: bool = True
    include_l1_working: bool = True
    top_k: int = Field(default=8, ge=1, le=30)


class VFSCompact(Owner):
    dir_path: str = Field(min_length=1)


class VFSRollback(Owner):
    path: str | None = None
    snapshot_id: str | None = None
    dream_batch_id: str | None = None


class ReleasableRLock:
    """Reentrant lock that can temporarily yield ownership around blocking remote LLM / network I/O."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._tls = local()

    def _depth(self) -> int:
        return int(getattr(self._tls, "depth", 0))

    def acquire(self) -> bool:
        ok = self._lock.acquire()
        if ok:
            self._tls.depth = self._depth() + 1
        return ok

    def release(self) -> None:
        self._tls.depth = max(0, self._depth() - 1)
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False

    @contextmanager
    def release_for_io(self):
        """Release all reentrant holds on the current thread across blocking I/O, then re-acquire."""
        held = self._depth()
        for _ in range(held):
            self._lock.release()
        self._tls.depth = 0
        try:
            yield
        finally:
            for _ in range(held):
                self._lock.acquire()
            self._tls.depth = held


def _wrap_llm_for_lock(llm, lock: ReleasableRLock):
    from agentmem_core.llm import MockLLMClient

    if llm is None or getattr(llm, "_releases_server_lock", False):
        return llm

    if isinstance(llm, MockLLMClient):
        class _UnlockingMockLLM(MockLLMClient):
            _releases_server_lock = True

            def __init__(self, target):
                self._target = target

            def complete(self, *args, **kwargs):
                with lock.release_for_io():
                    return self._target.complete(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._target, name)

        return _UnlockingMockLLM(llm)

    class _UnlockingLLM:
        _releases_server_lock = True

        def __init__(self, target):
            self._target = target

        def complete(self, *args, **kwargs):
            with lock.release_for_io():
                return self._target.complete(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._target, name)

    return _UnlockingLLM(llm)


def create_app(
    *,
    db_url=None,
    api_key=None,
    tenant_tokens=None,
    engine=None,
    vfs_db_url=None,
    vfs_engine=None,
    unified_engine=None,
    conversation_tools=None,
    conversation_tool_timeout=10.0,
):
    from agentmem_core.adapters.conversations import build_conversation_router
    from agentmem_core.adapters.http import build_unified_router
    from agentmem_core.conversations import ConversationMemory
    from agentmem_core.compat.v1_shim import UnifiedV1Shim, UnifiedVFSShim, attach_v1_deprecation_middleware
    from agentmem_core.core import UnifiedMemoryEngine
    from agentmem_core.env import getenv_compat

    authorizer = TenantAuthorizer.from_config(api_key=api_key, tenant_tokens=tenant_tokens)
    lock = ReleasableRLock()

    def _get_unified(app) -> UnifiedMemoryEngine:
        if app.state.unified is None:
            app.state.unified = UnifiedMemoryEngine(db_url=db_url)
            app.state.unified.llm = _wrap_llm_for_lock(app.state.unified.llm, lock)
            app.state.unified_owned = True
        return app.state.unified

    def _get_conversation_memory(app) -> ConversationMemory:
        if app.state.conversation_memory is None:
            unified = _get_unified(app)
            app.state.conversation_memory = ConversationMemory(
                unified.store, tokenizer=unified.token_counter, tools=conversation_tools,
                operation_lock=lock, tool_timeout=conversation_tool_timeout,
            )
        return app.state.conversation_memory

    def _get_v1_shim(app) -> UnifiedV1Shim | None:
        if app.state.unified is not None:
            if app.state.v1_shim is None:
                app.state.v1_shim = UnifiedV1Shim(app.state.unified)
            return app.state.v1_shim
        return None

    def _get_vfs(app):
        # Legacy explicit vfs_engine / vfs_db_url override preserved for backward compatibility;
        # default single-core mode forwards /v2/vfs/* directly through UnifiedVFSShim onto UnifiedMemoryEngine!
        if app.state.vfs is not None:
            return app.state.vfs
        explicit_vfs_url = vfs_db_url or getenv_compat("VFS_DB_URL")
        if explicit_vfs_url:
            app.state.vfs = VFSMemoryEngine(db_url=explicit_vfs_url)
            app.state.vfs_owned = True
            return app.state.vfs
        if app.state.vfs_shim is None:
            app.state.vfs_shim = UnifiedVFSShim(_get_unified(app))
        return app.state.vfs_shim

    @asynccontextmanager
    async def lifespan(app):
        saved_llms: list[tuple[object, object]] = []
        if unified_engine is not None:
            app.state.unified = unified_engine
            app.state.unified_owned = False
            app.state.engine = engine or CognitiveMemoryEngine.from_unified(unified_engine)
            app.state.engine_owned = False
        elif engine is not None:
            app.state.engine = engine
            app.state.engine_owned = False
            app.state.unified = None
            app.state.unified_owned = False
        else:
            # Default: single unified core shared across /v2/memory/*, /v1/* shim, and /v2/vfs/* shim
            app.state.unified = UnifiedMemoryEngine(db_url=db_url)
            app.state.unified_owned = True
            app.state.engine = CognitiveMemoryEngine.from_unified(app.state.unified)
            app.state.engine_owned = False
        for target_obj in (app.state.unified, app.state.engine):
            if target_obj is not None and hasattr(target_obj, "llm"):
                orig = target_obj.llm
                wrapped = _wrap_llm_for_lock(orig, lock)
                if wrapped is not orig:
                    saved_llms.append((target_obj, orig))
                    target_obj.llm = wrapped
        app.state.vfs = vfs_engine
        app.state.vfs_owned = False
        app.state.v1_shim = None
        app.state.vfs_shim = None
        app.state.conversation_memory = None
        try:
            yield
        finally:
            for target_obj, orig in saved_llms:
                target_obj.llm = orig
            if app.state.unified is not None and app.state.unified_owned:
                app.state.unified.close()
            elif app.state.engine_owned:
                app.state.engine.store.close()
            if app.state.vfs is not None and app.state.vfs_owned:
                app.state.vfs.close()

    def authenticate(request: Request, authorization: str | None = Header(default=None)):
        try:
            principal = authorizer.authenticate_header(authorization)
        except AuthenticationError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc
        route = getattr(request.scope.get("route"), "path", "")
        if principal.workspace_only and not route.startswith("/v3/workspaces/"):
            raise HTTPException(403, "credential is restricted to workspace routes")
        request.state.principal = principal

    def _authorize(
        request: Request,
        user_id: str,
        agent_id: str = "default",
        *,
        scope_key=None,
        scope_chain=None,
        tool_name: str | None = None,
        tool_args: dict | None = None,
    ) -> None:
        principal = getattr(request.state, "principal", None)
        if principal is None:
            raise HTTPException(401, "missing authenticated principal", headers={"WWW-Authenticate": "Bearer"})
        try:
            authorizer.authorize(
                principal,
                user_id=user_id,
                agent_id=agent_id,
                scope_key=scope_key,
                scope_chain=scope_chain,
                tool_name=tool_name,
                tool_args=tool_args,
            )
        except TenantAuthorizationError as exc:
            raise HTTPException(403, str(exc)) from exc

    app = FastAPI(title="Agent Memory Engine", lifespan=lifespan, dependencies=[Depends(authenticate)])
    attach_v1_deprecation_middleware(app)
    app.include_router(build_unified_router(lambda: _get_unified(app), lock, authorize=_authorize))
    app.include_router(build_conversation_router(
        _get_conversation_memory, lock, auth_required=authorizer.auth_required,
    ))

    @app.exception_handler(TenantAuthorizationError)
    async def forbidden_tenant(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(error)}, status_code=403)

    @app.exception_handler(ValueError)
    async def bad_input(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.exception_handler(OptimisticLockError)
    async def lock_conflict(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse(
            {"detail": str(error), "path": error.path, "expected_version": error.expected_version, "actual_version": error.actual_version},
            status_code=409,
        )

    @app.exception_handler(FileNotFoundError)
    async def not_found(request, error):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.get("/health")
    def health():
        with lock:
            return {**app.state.engine.store.health_check(), "auth_mode": authorizer.auth_mode}

    @app.post("/v1/memories/retain", include_in_schema=False)
    @app.post("/v1/retain")
    def retain(body: Retain, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        scope = {**body.owner(), "session_id": body.session_id or "default"}
        with lock:
            service = app.state.engine
            if body.buffered_turn_id is not None:
                if body.model_fields_set - {"user_id", "agent_id", "session_id", "text", "buffered_turn_id"}:
                    raise ValueError("a retained buffered turn keeps its original metadata")
                return service.retain(body.text, buffered_turn_id=body.buffered_turn_id, **scope)
            if body.turns is not None:
                if body.text is not None or body.epistemic_scope is not None or body.expires_at is not None or body.ttl_seconds is not None:
                    raise ValueError("provide either turns or a single memory")
                shim = _get_v1_shim(app)
                if shim is not None:
                    return {"turns": [shim.retain_turn(**turn.model_dump(), **scope) for turn in body.turns]}
                return {"turns": [service.retain(**turn.model_dump(), **scope) for turn in body.turns]}
            if not body.text or not body.text.strip():
                raise ValueError("nonempty text is required")
            chronicle = dict(mention_time=body.mention_time, speaker=body.speaker)
            expiry = dict(ttl_seconds=body.ttl_seconds, expires_at=_timestamp(body.expires_at), valid_from=_timestamp(body.valid_from))
            if body.epistemic_scope or body.memory_type == "procedural" or body.source_turn_ids or body.zkeys or body.is_constraint:
                turns = body.source_turn_ids
                if not turns:
                    from agentmem_core.foresight import interval
                    mention = parse_session_clock(body.mention_time)
                    stamp = (mention if mention is not None else service._now()) if body.timestamp is None else body.timestamp
                    interval(body.text, stamp, **expiry)
                    if body.memory_type == "procedural" and not body.trigger.strip():
                        raise ValueError("procedural memory requires a trigger condition")
                    with service.store.transaction():
                        turn = service.store.append_turn(body.text, stamp, scope=(scope["user_id"], scope["agent_id"], scope["session_id"]),
                                                         role=body.role, event_ts=body.event_time, speaker=body.speaker,
                                                         mention_time=mention)
                        memory_id = service.remember(body.text, **scope, source_turn_ids=[turn], timestamp=stamp,
                            memory_type=body.memory_type, epistemic_scope=body.epistemic_scope, trigger=body.trigger,
                            confidence=body.confidence, is_constraint=body.is_constraint, zkeys=body.zkeys, **expiry, **chronicle)
                    return {"id": memory_id, "turn_id": turn}
                return {"id": service.remember(body.text, **scope, source_turn_ids=turns, timestamp=body.timestamp,
                    memory_type=body.memory_type, epistemic_scope=body.epistemic_scope, trigger=body.trigger,
                    confidence=body.confidence, is_constraint=body.is_constraint, zkeys=body.zkeys, **expiry, **chronicle)}
            shim = _get_v1_shim(app)
            if shim is not None:
                return shim.retain_turn(body.text, **scope, role=body.role, timestamp=body.timestamp, event_time=body.event_time, **expiry, **chronicle)
            return service.retain(body.text, **scope, role=body.role, timestamp=body.timestamp, event_time=body.event_time, **expiry, **chronicle)

    @app.post("/v1/memories/recall", include_in_schema=False)
    @app.post("/v1/recall")
    def recall(body: Recall, response: Response, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        start, end = _timestamp(body.time_start), _timestamp(body.time_end)
        if start is not None and end is not None and start >= end:
            raise ValueError("time_start must precede time_end")
        filters = RecallFilter(
            scopes=tuple(body.scopes) if body.scopes else None,
            time_start=start,
            time_end=end,
            session_provenance=body.session_id is not None,
        )
        args = body.model_dump(exclude={"assemble", "time_start", "time_end", "task_id", "include_short_term"})
        if not {"token_budget", "packing_mode", "reference_time"} & body.model_fields_set:
            args["packing_mode"] = "top_k"
        with lock:
            if app.state.unified is not None:
                ref_ts = _timestamp(body.reference_time) if body.reference_time is not None else body.timestamp
                u_args = {
                    "query": body.query,
                    "user_id": body.user_id,
                    "agent_id": body.agent_id,
                    "session_id": body.session_id,
                    "mode": body.mode,
                    "include_cold": body.include_cold,
                    "top_k": body.top_k,
                    "reference_time": ref_ts,
                    "packing_mode": args.get("packing_mode"),
                    "token_budget": body.token_budget,
                    "filters": filters,
                }
                result = (
                    app.state.unified.build_context(**u_args)
                    if body.assemble
                    else app.state.unified.recall(**u_args)
                )
            else:
                service = app.state.engine
                result = (service.build_context(**args, filters=filters, task_id=body.task_id,
                                                include_short_term=body.include_short_term) if body.assemble else
                          service.recall(**args, filters=filters, read_only=True))
        response.headers["X-Retrieval-Ms"] = f"{result['retrieval_ms']:.3f}"
        return result

    @app.post("/v1/memories/reflect", include_in_schema=False)
    @app.post("/v1/reflect")
    def reflect(body: ReasonRequest, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            if app.state.unified is not None:
                ref_ts = _timestamp(body.reference_time) if body.reference_time is not None else body.timestamp
                return app.state.unified.reflect(
                    body.query,
                    user_id=body.user_id,
                    agent_id=body.agent_id,
                    session_id=body.session_id or "default",
                    reference_time=ref_ts,
                    token_budget=body.token_budget,
                )
            return app.state.engine.reflect(**body.model_dump())

    @app.post("/v1/answer")
    def answer(body: ReasonRequest, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            if app.state.unified is not None:
                ref_ts = _timestamp(body.reference_time) if body.reference_time is not None else body.timestamp
                return app.state.unified.answer(
                    body.query,
                    user_id=body.user_id,
                    agent_id=body.agent_id,
                    session_id=body.session_id,
                    reference_time=ref_ts,
                    token_budget=body.token_budget,
                )
            return app.state.engine.answer(**body.model_dump())

    @app.post("/v1/consolidate")
    def consolidate(body: Maintenance, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return app.state.engine.maintain(**body.model_dump(exclude={"session_id"}))

    @app.post("/v1/turns/buffer")
    def buffer_turn(body: Buffer, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return {"turn_id": app.state.engine.buffer_turn(
                **body.model_dump(exclude={"user_id", "agent_id", "session_id"}), **body.session_owner())}

    @app.post("/v1/tasks")
    def start_task(body: TaskStart, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            task_id = app.state.engine.start_task(body.goal, body.task_id, body.ttl_sec, **body.session_owner())
            return {"task_id": task_id}

    @app.post("/v1/tasks/{task_id}/workspace")
    def task_workspace(task_id: str, body: Owner, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return app.state.engine.get_task_workspace(task_id, **body.session_owner())

    @app.post("/v1/tasks/{task_id}/items")
    def add_task_item(task_id: str, body: WorkItem, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            item = app.state.engine.record_task_evidence(
                task_id, body.content, body.item_type, body.source_refs, **body.session_owner())
            return {"item_id": item}

    @app.post("/v1/tasks/{task_id}/items/{item_id}/verify")
    def verify_item(task_id: str, item_id: str, body: Verification, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            app.state.engine.verify_task_item(task_id, item_id, body.status, body.verifier_ref, **body.session_owner())
            return {"verification_status": body.status}

    @app.post("/v1/tasks/{task_id}/checkpoint")
    def checkpoint_task(task_id: str, body: TaskCheckpoint, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return {"checkpoint": app.state.engine.checkpoint_task(task_id, body.state_dict, **body.session_owner())}

    @app.post("/v1/tasks/{task_id}/resume")
    def resume_task(task_id: str, body: Owner, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return {"checkpoint": app.state.engine.resume_task(task_id, **body.session_owner())}

    @app.post("/v1/tasks/{task_id}/commit")
    def commit_task(task_id: str, body: Owner, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return {"promoted": app.state.engine.commit_task(task_id, **body.session_owner())}

    @app.post("/v1/memories/drilldown", include_in_schema=False)
    @app.post("/v1/drilldown")
    def drilldown(body: Drilldown, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return app.state.engine.store.fetch_raw_window(body.turn_ids, body.window, **body.owner(), session_id=body.session_id)

    @app.get("/v1/memories/history/{target:path}", include_in_schema=False)
    @app.get("/v1/history/{target:path}")
    def history(target, request: Request, user_id: str = "default", agent_id: str = "default", session_id: str | None = None):
        _authorize(request, user_id, agent_id)
        with lock:
            return app.state.engine.store.memory_history(target, scope=(user_id, agent_id, session_id))

    @app.delete("/v1/memories/{id}")
    def forget(id, request: Request, hard: bool = False, user_id: str = "default", agent_id: str = "default", session_id: str | None = None):
        _authorize(request, user_id, agent_id)
        with lock:
            service = app.state.engine
            if session_id is not None and service.store.get_line(id, scope=(user_id, agent_id, session_id)) is None:
                return {"deleted": False}
            return {"deleted": service.forget(id, hard=hard, user_id=user_id, agent_id=agent_id)}

    @app.get("/v1/tools/schema")
    def schema():
        with lock:
            if app.state.unified is not None:
                from agentmem_core.tools import MemoryTools

                return list(MemoryTools(app.state.unified, "default", "default", None))
            return app.state.engine.as_tools()

    @app.post("/v1/tools/dispatch")
    def dispatch(body: Dispatch, request: Request):
        parsed_args = body.arguments if isinstance(body.arguments, dict) else None
        if parsed_args is None and isinstance(body.arguments, str):
            try:
                decoded = json.loads(body.arguments)
                parsed_args = decoded if isinstance(decoded, dict) else None
            except Exception:
                parsed_args = None
        _authorize(request, body.user_id, body.agent_id, tool_name=body.name, tool_args=parsed_args)
        with lock:
            if body.name == "memory_search":
                shim = _get_v1_shim(app)
                if shim is not None:
                    args = body.arguments if isinstance(body.arguments, dict) else json.loads(body.arguments)
                    rec = shim.recall(
                        args.get("query", ""),
                        **body.owner(),
                        session_id=body.session_id,
                        top_k=args.get("top_k", 10),
                        include_cold=bool(args.get("include_cold", False)),
                    )
                    return [
                        {"id": f["id"], "text": f.get("text") or f.get("plain", ""), "score": f.get("final_score", 0.0), "source_turn_ids": f.get("source_turn_ids", [])}
                        for f in rec.get("ranked", ())
                    ]
            return app.state.engine.dispatch_tool(body.name, body.arguments, **body.owner(),
                                                  session_id=body.session_id, tool_call_id=body.tool_call_id)

    # ---- v2 VFS Memory Engine endpoints (shim to UnifiedMemoryEngine by default) ----

    @app.get("/v2/vfs/health")
    def vfs_health():
        with lock:
            vfs = _get_vfs(app)
            info = vfs.health_check() if hasattr(vfs, "health_check") else vfs.store.health_check()
            return {**info, "auth_mode": authorizer.auth_mode}

    @app.post("/v2/vfs/transcripts")
    def vfs_append_transcript(body: VFSTranscript, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            rec = _get_vfs(app).append_transcript(
                body.text, role=body.role, timestamp=body.timestamp, speaker=body.speaker,
                metadata=body.metadata, **body.session_owner(),
            )
            if isinstance(rec, dict):
                return rec
            return {"transcript_id": rec.transcript_id, "session_id": rec.session_id, "timestamp": rec.timestamp}

    @app.post("/v2/vfs/write")
    def vfs_write(body: VFSWrite, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return _get_vfs(app).write(**body.model_dump(exclude={"user_id", "agent_id", "session_id"}), **body.owner())

    @app.post("/v2/vfs/write-rule")
    def vfs_write_rule(body: VFSWriteRule, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return _get_vfs(app).write_rule(**body.model_dump(exclude={"user_id", "agent_id", "session_id"}), **body.owner())

    @app.post("/v2/vfs/read-note")
    def vfs_read_note(body: VFSPath, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            node = _get_vfs(app).read_note(body.path, **body.owner())
            if node is None:
                raise FileNotFoundError(f"VFS node not found: {body.path}")
            return node

    @app.post("/v2/vfs/tree")
    def vfs_tree(body: VFSPath, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            vfs = _get_vfs(app)
            if hasattr(vfs, "store"):
                outline = vfs.tree_outline(path=body.path, layer=body.layer or "L2", **body.owner())
            else:
                outline = vfs.tree_outline(path=body.path, **body.owner())
            return {"path": body.path, "outline": outline}

    @app.post("/v2/vfs/search")
    def vfs_search(body: VFSSearch, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            tags = tuple(body.salience_tags) if body.salience_tags else None
            return _get_vfs(app).search(
                body.query, path_prefix=body.path_prefix, verified_only=body.verified_only,
                salience_tags=tags, reference_time=body.reference_time, top_k=body.top_k, **body.owner(),
            )

    @app.post("/v2/vfs/context")
    def vfs_context(body: VFSContext, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return _get_vfs(app).build_context(**body.model_dump(exclude={"user_id", "agent_id", "session_id"}), **body.owner())

    @app.post("/v2/vfs/compact")
    def vfs_compact(body: VFSCompact, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            return _get_vfs(app).compact_directory(body.dir_path, **body.owner())

    @app.post("/v2/vfs/rollback")
    def vfs_rollback(body: VFSRollback, request: Request):
        _authorize(request, body.user_id, body.agent_id)
        with lock:
            vfs = _get_vfs(app)
            if not hasattr(vfs, "store"):
                return vfs.rollback(path=body.path, snapshot_id=body.snapshot_id, dream_batch_id=body.dream_batch_id, **body.owner())
            if body.dream_batch_id:
                return {"restored": vfs.rollback_batch(body.dream_batch_id, **body.owner())}
            if body.path:
                return vfs.rollback(body.path, snapshot_id=body.snapshot_id, **body.owner())
            raise ValueError("rollback requires either dream_batch_id or path")

    @app.get("/v2/vfs/tools/schema")
    def vfs_tools_schema():
        with lock:
            vfs = _get_vfs(app)
            return vfs.as_tools() if hasattr(vfs, "store") else _get_unified(app).as_tools().openai_definitions()

    @app.post("/v2/vfs/tools/dispatch")
    def vfs_tools_dispatch(body: Dispatch, request: Request):
        parsed_args = body.arguments if isinstance(body.arguments, dict) else None
        if parsed_args is None and isinstance(body.arguments, str):
            try:
                decoded = json.loads(body.arguments)
                parsed_args = decoded if isinstance(decoded, dict) else None
            except Exception:
                parsed_args = None
        _authorize(request, body.user_id, body.agent_id, tool_name=body.name, tool_args=parsed_args)
        with lock:
            vfs = _get_vfs(app)
            if hasattr(vfs, "store"):
                return vfs.as_tools(**body.owner()).dispatch_tool(body.name, body.arguments)
            return _get_unified(app).dispatch_tool(body.name, body.arguments, **body.owner(), session_id=body.session_id)

    return app
