"""OpenAI Codex CLI host integration: .codex/config.toml MCP server, AGENTS.md snippet & notify hook."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agentmem_core.core.code_anchors import normalize_rel_path
from agentmem_core.core.engine import UnifiedMemoryEngine
from agentmem_core.core.signals import AgentEvent
from agentmem_core.hosts.claude_code import _init_host_sharing_state

_CODEX_BLOCK_START = "# >>> agentmem-core codex mcp >>>"
_CODEX_BLOCK_END = "# <<< agentmem-core codex mcp <<<"


def _default_repo_id(repo_root: Path) -> str:
    return repo_root.resolve().name or "repo"


def _default_db_path(repo_root: Path, *, agent_id: str = "codex", isolate_host: bool = False) -> Path:
    base = repo_root.resolve() / ".agentmem"
    if isolate_host:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", agent_id).strip("_") or "codex"
        return base / f"memory.{safe}.db"
    return base / "memory.db"


def render_codex_config_toml(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    agent_id: str = "codex",
    profile: str = "coding",
    repo_id: str | None = None,
    isolate_host: bool = False,
    command: str = "agentmem-core",
) -> str:
    root = Path(repo_root).resolve()
    eff_db = str(Path(db_path).resolve()) if db_path else str(_default_db_path(root, agent_id=agent_id, isolate_host=isolate_host))
    eff_repo = repo_id or _default_repo_id(root)
    args = [
        "--db-url",
        eff_db,
        "mcp-serve",
        "--profile",
        profile,
        "--user-id",
        user_id,
        "--agent-id",
        agent_id,
        "--repo-id",
        eff_repo,
        "--repo-root",
        str(root),
    ]
    args_toml = ", ".join(json.dumps(a) for a in args)
    return "\n".join(
        [
            _CODEX_BLOCK_START,
            "[mcp_servers.agentmem]",
            f"command = {json.dumps(command)}",
            f"args = [{args_toml}]",
            "startup_timeout_sec = 10",
            "tool_timeout_sec = 30",
            _CODEX_BLOCK_END,
            "",
        ]
    )


def render_codex_agents_snippet(repo_id: str) -> str:
    return "\n".join(
        [
            "## Agent Memory (`agentmem-core` via MCP)",
            f"- Before editing unfamiliar files in `{repo_id}`, call `memory_ambient_context` with active files/errors (0 LLM calls, <10ms).",
            "- After resolving a test/build failure (`fail -> pass`) or receiving a durable user correction, call `memory_ingest_event` or `memory_write_rule` with `anchors`.",
            "- After major code or dependency changes, call `memory_verify_anchors` so outdated rules are flagged `stale`.",
            "- If a cross-agent sharing notice appears on first access from a new agent_id, confirm `share` or `isolate` via `memory_configure_sharing`.",
            "",
        ]
    )


def handle_codex_hook(
    event_name: str,
    payload: dict[str, Any],
    engine: UnifiedMemoryEngine,
    *,
    user_id: str = "default",
    agent_id: str = "codex",
    repo_id: str | None = None,
    repo_root: str | Path | None = None,
    profile: str = "coding",
) -> dict[str, Any]:
    """Process Codex CLI notify/turn/tool JSON payloads through C1/C2/C3 unified pipelines."""
    root = Path(repo_root).resolve() if repo_root is not None else None
    eff_repo = repo_id or (_default_repo_id(root) if root is not None else "default")
    session_id = str(payload.get("thread_id") or payload.get("session_id") or "codex-session")
    ev = event_name.strip().casefold()

    if ev in {"ambient", "pre-turn", "prompt"}:
        query = str(payload.get("prompt") or payload.get("query") or "")
        files: list[str] = []
        for p in payload.get("active_files") or ():
            try:
                files.append(normalize_rel_path(p))
            except ValueError:
                continue
        amb = engine.ambient_context(
            query,
            active_files=files,
            error_text=str(payload.get("error_text") or ""),
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            repo_id=eff_repo,
            profile=profile,
        )
        sharing = amb.get("cross_agent_sharing")
        parts = [p for p in (amb["system_prefix"], amb["dynamic_memory"]) if p]
        if sharing and sharing.get("needs_confirmation") and sharing.get("prompt"):
            parts.insert(0, f"[Memory Sharing Notice] {sharing['prompt']}")
        return {
            "host": "codex",
            "event": event_name,
            "context": "\n\n".join(parts),
            "llm_calls": amb["llm_calls"],
            "ambient_ms": amb["ambient_ms"],
            **({"cross_agent_sharing": sharing} if sharing and sharing.get("needs_confirmation") else {}),
        }

    if ev in {"tool", "exec", "notify", "agent-turn-complete"}:
        if "command" in payload or "exit_code" in payload:
            safe_paths: list[str] = []
            for p in payload.get("file_paths") or ():
                try:
                    safe_paths.append(normalize_rel_path(p))
                except ValueError:
                    continue
            res = engine.ingest_event(
                AgentEvent(
                    event_type="tool_result",
                    tool_name=str(payload.get("tool_name") or "shell"),
                    command=str(payload.get("command") or ""),
                    exit_code=payload.get("exit_code"),
                    text=str(payload.get("output") or payload.get("text") or ""),
                    file_paths=tuple(safe_paths),
                ),
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                repo_id=eff_repo,
                repo_root=root,
                profile=profile,
            )
            return {"host": "codex", "event": event_name, "result": res}
        changed: list[str] = []
        for p in payload.get("changed_files") or ():
            try:
                changed.append(normalize_rel_path(p))
            except ValueError:
                continue
        if changed or root is not None:
            drift = engine.verify_anchors(
                repo_root=root,
                changed_files=changed or None,
                user_id=user_id,
                agent_id=agent_id,
                repo_id=eff_repo,
            )
            return {"host": "codex", "event": event_name, "stale_check": drift}

    return {"host": "codex", "event": event_name, "ignored": True}


def install_codex(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    agent_id: str = "codex",
    profile: str = "coding",
    repo_id: str | None = None,
    isolate_host: bool = False,
    command: str = "agentmem-core",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Install/merge agentmem-core MCP server stanza into ``.codex/config.toml``."""
    root = Path(repo_root).resolve()
    eff_repo = repo_id or _default_repo_id(root)
    eff_db_path = Path(db_path).resolve() if db_path else _default_db_path(root, agent_id=agent_id, isolate_host=isolate_host)
    config_path = root / ".codex" / "config.toml"
    stanza = render_codex_config_toml(
        root,
        db_path=eff_db_path,
        user_id=user_id,
        agent_id=agent_id,
        profile=profile,
        repo_id=eff_repo,
        isolate_host=isolate_host,
        command=command,
    )

    existing = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    if _CODEX_BLOCK_START in existing and _CODEX_BLOCK_END in existing:
        before = existing.split(_CODEX_BLOCK_START, 1)[0].rstrip()
        after = existing.split(_CODEX_BLOCK_END, 1)[1].lstrip()
        merged = "\n\n".join(p for p in (before, stanza.strip(), after) if p) + "\n"
    else:
        merged = (existing.rstrip() + "\n\n" + stanza) if existing.strip() else stanza

    sharing_status: dict[str, Any] | None = None
    if not dry_run:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(merged, encoding="utf-8")
        sharing_status = _init_host_sharing_state(
            eff_db_path,
            user_id=user_id,
            agent_id=agent_id,
            repo_id=eff_repo,
            isolate_host=isolate_host,
            profile=profile,
        )

    return {
        "host": "codex",
        "agent_id": agent_id,
        "isolate_host": isolate_host,
        "db_path": str(eff_db_path),
        "dry_run": dry_run,
        "files": [str(config_path)],
        "config_toml": merged,
        "agents_md_snippet": render_codex_agents_snippet(eff_repo),
        **({"cross_agent_sharing": sharing_status} if sharing_status is not None else {}),
    }
