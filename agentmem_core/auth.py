"""Server-side HTTP authentication and principal-to-tenant authorization binding.

Ensures database-level ``(user_id, agent_id)`` partitioning is backed by explicit HTTP
request-identity authorization so a credential for Tenant A can never read, write, or
delete Tenant B's memories (fail-closed HTTP 403).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from secrets import compare_digest
from typing import Any

from agentmem_core.core.scopes import ScopeChain, normalize_scope_key
from agentmem_core.env import getenv_compat


class AuthenticationError(PermissionError):
    """Raised when Bearer credentials are missing or invalid (HTTP 401)."""


class TenantAuthorizationError(PermissionError):
    """Raised when an authenticated principal attempts unauthorized tenant access (HTTP 403)."""


@dataclass(frozen=True)
class AuthPrincipal:
    """Resolved server-side caller identity and its authorized tenant partition."""

    principal_id: str
    allowed_user_ids: frozenset[str] | None = None
    allowed_agent_ids: frozenset[str] | None = None
    is_admin: bool = False
    workspace_only: bool = False

    def can_access(self, user_id: str, agent_id: str = "default") -> bool:
        if self.is_admin:
            return True
        if self.allowed_user_ids is None or user_id not in self.allowed_user_ids:
            return False
        if self.allowed_agent_ids is not None and agent_id not in self.allowed_agent_ids:
            return False
        return True


def _coerce_principal(token_label: str, raw: AuthPrincipal | dict[str, Any]) -> AuthPrincipal:
    if isinstance(raw, AuthPrincipal):
        return raw
    if not isinstance(raw, dict):
        raise ValueError(f"tenant token spec for {token_label!r} must be a mapping or AuthPrincipal")
    pid = str(raw.get("principal_id") or token_label)
    is_admin = bool(raw.get("is_admin", False))
    raw_users = raw.get("user_ids")
    if raw_users is None and raw.get("user_id") is not None:
        raw_users = [raw["user_id"]]
    allowed_users = (
        frozenset(str(u).strip() for u in raw_users if str(u).strip())
        if raw_users is not None
        else (None if is_admin else frozenset())
    )
    raw_agents = raw.get("agent_ids")
    if raw_agents is None and raw.get("agent_id") is not None:
        raw_agents = [raw["agent_id"]]
    allowed_agents = (
        frozenset(str(a).strip() for a in raw_agents if str(a).strip())
        if raw_agents is not None
        else None
    )
    if not is_admin and not allowed_users:
        raise ValueError(
            f"non-admin tenant principal {pid!r} must declare at least one allowed user_id"
        )
    return AuthPrincipal(
        principal_id=pid,
        allowed_user_ids=allowed_users,
        allowed_agent_ids=allowed_agents,
        is_admin=is_admin,
        workspace_only=bool(raw.get("workspace_only", False)),
    )


def _extract_user_scopes(scope_key: Any = None, scope_chain: Any = None) -> set[str]:
    users: set[str] = set()
    if scope_key:
        norm = normalize_scope_key(str(scope_key))
        if norm.startswith("user:"):
            users.add(norm.split(":", 1)[1])
    chain = ScopeChain.coerce(scope_chain)
    if chain is not None:
        for item in chain.scopes:
            if item.startswith("user:"):
                users.add(item.split(":", 1)[1])
    return users


class TenantAuthorizer:
    """Constant-time Bearer token authenticator + fail-closed tenant partition authorizer."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        tenant_tokens: dict[str, AuthPrincipal | dict[str, Any]] | None = None,
    ):
        self._admin_key = str(api_key).strip() if api_key else None
        self._tokens: list[tuple[bytes, AuthPrincipal]] = []
        for idx, (tok, spec) in enumerate((tenant_tokens or {}).items()):
            clean_tok = str(tok or "").strip()
            if not clean_tok:
                raise ValueError("tenant token secret must be non-empty")
            principal = _coerce_principal(f"tenant-{idx + 1}", spec)
            self._tokens.append((f"Bearer {clean_tok}".encode("utf-8"), principal))

    @classmethod
    def from_config(
        cls,
        *,
        api_key: str | None = None,
        tenant_tokens: dict[str, AuthPrincipal | dict[str, Any]] | str | None = None,
    ) -> "TenantAuthorizer":
        eff_key = getenv_compat("API_KEY") if api_key is None else api_key
        eff_tokens = getenv_compat("TENANT_TOKENS") if tenant_tokens is None else tenant_tokens
        parsed_tokens: dict[str, Any] | None = None
        if isinstance(eff_tokens, str):
            raw_str = eff_tokens.strip()
            if raw_str:
                loaded = json.loads(raw_str)
                if not isinstance(loaded, dict):
                    raise ValueError("AGENTMEM_CORE_TENANT_TOKENS must be a JSON object mapping token -> spec")
                parsed_tokens = loaded
        elif eff_tokens is not None:
            parsed_tokens = dict(eff_tokens)
        return cls(api_key=eff_key, tenant_tokens=parsed_tokens)

    @property
    def auth_required(self) -> bool:
        return bool(self._admin_key or self._tokens)

    @property
    def auth_mode(self) -> str:
        if self._tokens and self._admin_key:
            return "tenant_bound+admin_key"
        if self._tokens:
            return "tenant_bound"
        if self._admin_key:
            return "shared_key_single_tenant"
        return "unauthenticated_local_only"

    def authenticate_header(self, authorization: str | None) -> AuthPrincipal:
        if not self.auth_required:
            return AuthPrincipal(principal_id="local-anonymous", is_admin=True)
        provided = (authorization or "").encode("utf-8")
        matched: AuthPrincipal | None = None
        # Constant-time scan over every configured token (no early short-circuit)
        for expected_bytes, principal in self._tokens:
            if compare_digest(provided, expected_bytes):
                matched = principal
        if self._admin_key is not None:
            admin_bytes = f"Bearer {self._admin_key}".encode("utf-8")
            if compare_digest(provided, admin_bytes) and matched is None:
                matched = AuthPrincipal(principal_id="shared-admin-key", is_admin=True)
        if matched is None:
            raise AuthenticationError("invalid bearer credentials")
        return matched

    def authorize(
        self,
        principal: AuthPrincipal,
        *,
        user_id: str,
        agent_id: str = "default",
        scope_key: Any = None,
        scope_chain: Any = None,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
    ) -> None:
        if principal.is_admin:
            return
        if not principal.can_access(user_id, agent_id):
            raise TenantAuthorizationError(
                f"principal {principal.principal_id!r} is not authorized for tenant "
                f"(user_id={user_id!r}, agent_id={agent_id!r})"
            )
        # Prevent cross-tenant scope_key / scope_chain smuggling (e.g. user:victim inside scope_chain)
        for scoped_user in _extract_user_scopes(scope_key=scope_key, scope_chain=scope_chain):
            if principal.allowed_user_ids is None or scoped_user not in principal.allowed_user_ids:
                raise TenantAuthorizationError(
                    f"principal {principal.principal_id!r} is not authorized for scope 'user:{scoped_user}'"
                )
        # An agent-pinned principal cannot escalate to cross-agent sharing across unauthorized agents
        if (
            principal.allowed_agent_ids is not None
            and tool_name in {"memory_configure_sharing", "memory_set_sharing"}
            and isinstance(tool_args, dict)
            and str(tool_args.get("mode") or "").strip().casefold() == "share"
        ):
            raise TenantAuthorizationError(
                f"agent-scoped principal {principal.principal_id!r} cannot enable cross-agent sharing"
            )
