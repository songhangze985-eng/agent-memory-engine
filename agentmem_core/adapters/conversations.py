"""HTTP API for isolated workspaces and role-specific conversation context."""
from contextlib import contextmanager
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agentmem_core.conversation_decisions import ToolExecutionTimeout
from agentmem_core.conversations import ConversationConflict, ConversationNotFound


Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=16000)]
EvidenceReference = tuple[
    Literal["memory", "profile"], Literal["private", "group", "workspace"],
    Identifier, Identifier, Annotated[int, Field(strict=True, ge=0)],
]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Role(Body):
    name: Identifier
    instructions: str = Field(default="", max_length=16000)
    tools: list[Identifier] = Field(default_factory=list, max_length=64)


class Conversation(Body):
    kind: Literal["private", "group"]
    agent_id: Identifier | None = None


class Membership(Body):
    present: bool


class ProfileField(Body):
    value: Text
    all_agents: bool = False
    agent_ids: list[Identifier] = Field(default_factory=list, max_length=128)
    group_ids: list[Identifier] = Field(default_factory=list, max_length=128)


class Message(Body):
    text: Text
    agent_id: Identifier | None = None
    context_token: str | None = Field(default=None, max_length=64)
    source_refs: list[tuple[Identifier, Identifier]] | None = Field(default=None, max_length=128)
    evidence_refs: list[EvidenceReference] | None = Field(default=None, max_length=4096)


class Memory(Body):
    value: Text
    source_message_id: Identifier


class Context(Body):
    query: str = Field(default="", max_length=16000)
    token_budget: int = Field(default=2048, ge=1, le=32768)
    recent_limit: int = Field(default=24, ge=0, le=100)
    include_prompt: bool = False
    user_message_id: Identifier | None = None


class ToolCall(Body):
    name: Identifier
    arguments: dict[str, Any]
    context_token: str = Field(min_length=64, max_length=64)


class DecisionPolicy(Body):
    tool_name: Identifier | None


class DecisionRequest(Body):
    context_token: str = Field(min_length=64, max_length=64)


class DecisionEvidence(DecisionRequest):
    source_message_id: Identifier
    proposed_value: Identifier | None = None


def build_conversation_router(get_memory, lock, *, auth_required):
    router = APIRouter(prefix="/v3/workspaces/{owner_id}", tags=["conversation memory"])

    @contextmanager
    def access(request, owner_id, agent_id=None, *, hold_lock=True):
        if not auth_required:
            raise HTTPException(401, "workspace API requires bearer credentials", headers={"WWW-Authenticate": "Bearer"})
        principal = request.state.principal
        if not principal.is_admin:
            if owner_id not in (principal.allowed_user_ids or ()):
                raise HTTPException(403, "workspace access denied")
            if principal.allowed_agent_ids is not None and agent_id not in principal.allowed_agent_ids:
                raise HTTPException(403, "role or owner access required")
        try:
            with lock:
                memory = get_memory(request.app)
                if hold_lock:
                    yield memory
                    return
            yield memory
        except ConversationNotFound as exc:
            raise HTTPException(404, str(exc)) from exc
        except ConversationConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ToolExecutionTimeout as exc:
            raise HTTPException(503, str(exc)) from exc

    @router.put("/roles/{agent_id}", status_code=204)
    def put_role(request: Request, owner_id: Identifier, agent_id: Identifier, body: Role):
        with access(request, owner_id) as memory:
            memory.put_role(owner_id, agent_id, **body.model_dump())

    @router.get("/profile")
    def list_profile(request: Request, owner_id: Identifier):
        with access(request, owner_id) as memory:
            return memory.list_profile(owner_id)

    @router.put("/profile/{key}", status_code=204)
    def put_profile(request: Request, owner_id: Identifier, key: Identifier, body: ProfileField):
        with access(request, owner_id) as memory:
            memory.put_profile(owner_id, key, **body.model_dump())

    @router.delete("/profile/{key}")
    def delete_profile(request: Request, owner_id: Identifier, key: Identifier):
        with access(request, owner_id) as memory:
            return {"deleted": memory.delete_profile(owner_id, key)}

    @router.put("/conversations/{conversation_id}", status_code=204)
    def put_conversation(request: Request, owner_id: Identifier, conversation_id: Identifier, body: Conversation):
        with access(request, owner_id) as memory:
            memory.put_conversation(owner_id, conversation_id, **body.model_dump())

    @router.put("/conversations/{conversation_id}/members/{agent_id}", status_code=204)
    def set_member(request: Request, owner_id: Identifier, conversation_id: Identifier, agent_id: Identifier, body: Membership):
        with access(request, owner_id) as memory:
            memory.set_member(owner_id, conversation_id, agent_id, **body.model_dump())

    @router.put("/conversations/{conversation_id}/messages/{message_id}")
    def append_message(request: Request, owner_id: Identifier, conversation_id: Identifier, message_id: Identifier, body: Message):
        with access(request, owner_id, body.agent_id) as memory:
            principal = request.state.principal
            trusted_evidence = principal.is_admin or principal.allowed_agent_ids is None
            if not trusted_evidence and body.evidence_refs is not None:
                raise HTTPException(403, "only workspace owners can select evidence references")
            return memory.append_message(owner_id, conversation_id, message_id, trusted_evidence=trusted_evidence,
                                         **body.model_dump())

    @router.delete("/conversations/{conversation_id}/messages/{message_id}")
    def delete_message(request: Request, owner_id: Identifier, conversation_id: Identifier, message_id: Identifier):
        with access(request, owner_id) as memory:
            return {"deleted": memory.delete_message(owner_id, conversation_id, message_id)}

    @router.put("/conversations/{conversation_id}/memories/{key}", status_code=204)
    def put_memory(request: Request, owner_id: Identifier, conversation_id: Identifier, key: Identifier, body: Memory):
        with access(request, owner_id) as memory:
            memory.put_memory(owner_id, conversation_id, key, **body.model_dump())

    @router.delete("/conversations/{conversation_id}/memories/{key}")
    def delete_memory(request: Request, owner_id: Identifier, conversation_id: Identifier, key: Identifier):
        with access(request, owner_id) as memory:
            return {"deleted": memory.delete_memory(owner_id, conversation_id, key)}

    @router.post("/conversations/{conversation_id}/roles/{agent_id}/context")
    def context(request: Request, owner_id: Identifier, conversation_id: Identifier, agent_id: Identifier, body: Context):
        with access(request, owner_id, agent_id) as memory:
            return memory.context(owner_id, conversation_id, agent_id, **body.model_dump())

    @router.post("/conversations/{conversation_id}/roles/{agent_id}/tools")
    def dispatch(request: Request, owner_id: Identifier, conversation_id: Identifier, agent_id: Identifier, body: ToolCall):
        with access(request, owner_id, agent_id, hold_lock=False) as memory:
            result = memory.dispatch_tool(owner_id, conversation_id, agent_id, **body.model_dump())
            return {"result": result}

    @router.put("/conversations/{conversation_id}/roles/{agent_id}/decision-policy", status_code=204)
    def decision_policy(request: Request, owner_id: Identifier, conversation_id: Identifier, agent_id: Identifier,
                        body: DecisionPolicy):
        with access(request, owner_id) as memory:
            memory.set_decision_policy(owner_id, conversation_id, agent_id, body.tool_name)

    @router.post("/conversations/{conversation_id}/roles/{agent_id}/decision-evidence")
    def decision_evidence(request: Request, owner_id: Identifier, conversation_id: Identifier, agent_id: Identifier,
                          body: DecisionEvidence):
        with access(request, owner_id, agent_id) as memory:
            return memory.collect_decision_evidence(owner_id, conversation_id, agent_id, **body.model_dump())

    @router.put("/conversations/{conversation_id}/roles/{agent_id}/decisions/{message_id}")
    def decision(request: Request, owner_id: Identifier, conversation_id: Identifier, agent_id: Identifier,
                 message_id: Identifier, body: DecisionRequest):
        with access(request, owner_id, agent_id, hold_lock=False) as memory:
            return memory.publish_decision(owner_id, conversation_id, agent_id, message_id, body.context_token)

    return router
