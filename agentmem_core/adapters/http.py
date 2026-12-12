"""Unified FastAPI router generated directly from UnifiedToolRegistry."""
from __future__ import annotations

from threading import RLock
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from agentmem_core.adapters.registry import TOOL_SPECS_BY_NAME, UnifiedToolRegistry
from agentmem_core.core.profiles import load_profile
from agentmem_core.vfs.models import OptimisticLockError


class ToolEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    user_id: str = Field(default="default", min_length=1)
    agent_id: str = Field(default="default", min_length=1)
    session_id: str | None = None


def build_unified_router(get_unified_engine, lock: RLock, *, authorize=None) -> APIRouter:
    """Generate all ``/v2/memory/*`` endpoints directly from ``UnifiedToolRegistry``."""
    router = APIRouter()

    @router.get("/v2/memory/tools")
    def list_tools():
        return {
            "openai_tools": UnifiedToolRegistry(None).openai_definitions(),
            "mcp_tools": UnifiedToolRegistry(None).mcp_definitions(),
        }

    def dispatch_tool(tool_name: str, body: ToolEnvelope, request: Request):
        if tool_name not in TOOL_SPECS_BY_NAME:
            raise HTTPException(404, f"unknown tool: {tool_name}")
        raw = body.model_dump()
        user_id = raw.pop("user_id")
        agent_id = raw.pop("agent_id")
        session_id = raw.pop("session_id")
        if authorize is not None:
            authorize(
                request,
                user_id,
                agent_id,
                scope_key=raw.get("scope_key"),
                scope_chain=raw.get("scope_chain"),
                tool_name=tool_name,
                tool_args=raw,
            )
        if raw.get("repo_root") is not None:
            raise HTTPException(422, "local repository paths are only supported by trusted local adapters")
        with lock:
            reg = UnifiedToolRegistry(get_unified_engine(), user_id=user_id, agent_id=agent_id, session_id=session_id)
            try:
                if raw.get("profile") is not None:
                    if not isinstance(raw["profile"], str):
                        raise ValueError("profile must be a registered name")
                    raw["profile"] = load_profile(raw["profile"], allow_path=False)
                return reg.dispatch(tool_name, raw)
            except OptimisticLockError as exc:
                raise HTTPException(409, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    router.add_api_route("/v2/memory/tools/{tool_name}", dispatch_tool, methods=["POST"])

    # Generate dedicated REST endpoints directly from the same ToolSpec table
    def make_handler(tool_name: str):
        def handler(body: ToolEnvelope, request: Request) -> Any:
            return dispatch_tool(tool_name, body, request)

        handler.__name__ = f"http_{tool_name}"
        return handler

    for spec in UnifiedToolRegistry.specs():
        if spec.http_path:
            router.add_api_route(spec.http_path, make_handler(spec.name), methods=[spec.http_method])
    return router
