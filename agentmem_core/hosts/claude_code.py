"""Claude Code (cc) host integration: .mcp.json + UserPromptSubmit / PostToolUse / Stop hooks."""
from __future__ import annotations

import json
import re
from contextlib import closing
from pathlib import Path
from typing import Any

from agentmem_core.core.code_anchors import (
    find_enclosing_symbols,
    normalize_rel_path,
    safe_resolve_under_root,
)
from agentmem_core.core.engine import UnifiedMemoryEngine
from agentmem_core.core.signals import AgentEvent, extract_traceback_symbols

_FILE_PATH_HINT = re.compile(r"\b([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|toml|json|yaml|yml|sql|sh|md))\b")
_SYMBOL_HINT_RE = re.compile(
    r"(?:::([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)|`([A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)?)(?:\(\))?`)"
)
_REPO_CORRECTION_HINT = re.compile(
    r"(?:`[^`]+`|\b(?:pytest|uv\s+run|poetry|npm|pnpm|yarn|cargo|go\s+test|make|docker|uvicorn|mypy|ruff|eslint|tsc|git\s+|src/|tests/|repo|repository|branch|migration|makefile|dockerfile)\b|"
    r"本仓库|这个仓库|本项目|这个项目|代码库|单测|测试命令|提交代码|不要提交|构建命令)",
    re.I,
)


def _default_repo_id(repo_root: Path) -> str:
    return repo_root.resolve().name or "repo"


def _default_db_path(repo_root: Path, *, agent_id: str = "claude-code", isolate_host: bool = False) -> Path:
    base = repo_root.resolve() / ".agentmem"
    if isolate_host:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", agent_id).strip("_") or "claude-code"
        return base / f"memory.{safe}.db"
    return base / "memory.db"


def _safe_extract_files(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in _FILE_PATH_HINT.finditer(text or ""):
        try:
            rel = normalize_rel_path(m.group(1))
        except ValueError:
            continue
        if rel and rel not in seen:
            seen.add(rel)
            out.append(rel)
    return out


def _extract_prompt_symbols(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in _SYMBOL_HINT_RE.finditer(text or ""):
        cand = (m.group(1) or m.group(2) or "").strip()
        if not cand or len(cand) < 2 or "." in cand and cand.split(".")[-1] in {"py", "ts", "tsx", "js", "jsx", "go", "rs", "md", "json", "toml", "yaml", "yml"}:
            continue
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def _extract_edited_symbols(repo_root: Path | None, rel_path: str, tool_input: dict[str, Any]) -> list[str]:
    """Locate enclosing symbol names for lines modified by Write/Edit/MultiEdit."""
    if repo_root is None or not rel_path:
        return []
    try:
        full = safe_resolve_under_root(repo_root, rel_path)
    except ValueError:
        return []
    if not full.is_file():
        return []
    file_text = full.read_text(encoding="utf-8", errors="replace")
    snippets: list[str] = []
    for key in ("new_string", "new_str"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            snippets.append(val)
    for edit in tool_input.get("edits") or ():
        if isinstance(edit, dict):
            val = edit.get("new_string") or edit.get("new_str")
            if isinstance(val, str) and val.strip():
                snippets.append(val)

    changed_lines: set[int] = set()
    for snip in snippets:
        idx = file_text.find(snip)
        if idx != -1:
            start_line = file_text.count("\n", 0, idx) + 1
            line_count = max(1, snip.count("\n") + 1)
            for ln in range(start_line, start_line + line_count):
                changed_lines.add(ln)
            continue
        # Fallback: locate first non-empty line of the replacement snippet
        first_nonempty = next((ln.strip() for ln in snip.splitlines() if ln.strip()), "")
        if first_nonempty:
            for lno, line in enumerate(file_text.splitlines(), start=1):
                if first_nonempty in line:
                    changed_lines.add(lno)
                    break

    if not changed_lines:
        return []
    return find_enclosing_symbols(file_text, changed_lines, suffix=full.suffix)


def _infer_correction_scope(prompt: str, *, user_id: str, repo_id: str, active_files: list[str]) -> str:
    if active_files or _REPO_CORRECTION_HINT.search(prompt or ""):
        return f"repo:{repo_id}"
    return f"user:{user_id}"


def _is_agentmem_hook_entry(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    for h in entry.get("hooks") or ():
        if isinstance(h, dict) and "agentmem-core" in str(h.get("command") or ""):
            return True
    return False


def _merge_hook_entries(existing: list[Any] | None, new_entries: list[dict[str, Any]]) -> list[Any]:
    preserved = [e for e in (existing or []) if not _is_agentmem_hook_entry(e)]
    return [*preserved, *new_entries]


def render_claude_code_mcp_config(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    agent_id: str = "claude-code",
    profile: str = "coding",
    repo_id: str | None = None,
    isolate_host: bool = False,
    command: str = "agentmem-core",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    eff_db = str(Path(db_path).resolve()) if db_path else str(_default_db_path(root, agent_id=agent_id, isolate_host=isolate_host))
    eff_repo = repo_id or _default_repo_id(root)
    return {
        "mcpServers": {
            "agentmem": {
                "command": command,
                "args": [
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
                ],
            }
        }
    }


def render_claude_code_hooks_config(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    agent_id: str = "claude-code",
    profile: str = "coding",
    repo_id: str | None = None,
    isolate_host: bool = False,
    command: str = "agentmem-core",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    eff_db = str(Path(db_path).resolve()) if db_path else str(_default_db_path(root, agent_id=agent_id, isolate_host=isolate_host))
    eff_repo = repo_id or _default_repo_id(root)
    base = (
        f'{command} --db-url "{eff_db}" host hook claude-code {{event}} '
        f'--profile {profile} --user-id "{user_id}" --agent-id "{agent_id}" --repo-id "{eff_repo}" --repo-root "{root}"'
    )
    return {
        "hooks": {
            "UserPromptSubmit": [
                {"hooks": [{"type": "command", "command": base.format(event="UserPromptSubmit")}]}
            ],
            "PostToolUse": [
                {"matcher": "Bash|Write|Edit|MultiEdit", "hooks": [{"type": "command", "command": base.format(event="PostToolUse")}]}
            ],
            "Stop": [
                {"hooks": [{"type": "command", "command": base.format(event="Stop")}]}
            ],
        }
    }


def handle_claude_code_hook(
    event_name: str,
    payload: dict[str, Any],
    engine: UnifiedMemoryEngine,
    *,
    user_id: str = "default",
    agent_id: str = "claude-code",
    repo_id: str | None = None,
    repo_root: str | Path | None = None,
    profile: str = "coding",
) -> dict[str, Any]:
    """Process one Claude Code hook JSON payload using C1 anchors, C2 signals, and C3 zero-LLM ambient recall."""
    root = Path(repo_root).resolve() if repo_root is not None else None
    eff_repo = repo_id or (_default_repo_id(root) if root is not None else "default")
    session_id = str(payload.get("session_id") or "cc-session")
    ev = event_name.strip()

    if ev == "UserPromptSubmit":
        prompt = str(payload.get("prompt") or payload.get("user_prompt") or "")
        active_files = _safe_extract_files(prompt)
        active_symbols = _extract_prompt_symbols(prompt)
        corr_scope = _infer_correction_scope(prompt, user_id=user_id, repo_id=eff_repo, active_files=active_files)
        corr = engine.ingest_event(
            AgentEvent(event_type="user_message", text=prompt, file_paths=tuple(active_files), symbols=tuple(active_symbols)),
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            scope_key=corr_scope,
            repo_id=eff_repo,
            repo_root=root,
            profile=profile,
        )
        amb = engine.ambient_context(
            prompt,
            active_files=active_files,
            active_symbols=active_symbols,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            repo_id=eff_repo,
            profile=profile,
        )
        sharing = corr.get("cross_agent_sharing") or amb.get("cross_agent_sharing")
        blocks = [p for p in (amb.get("system_prefix", ""), amb.get("dynamic_memory", "")) if p and p.strip()]
        if sharing and sharing.get("needs_confirmation") and sharing.get("prompt"):
            blocks.insert(0, f"[Memory Sharing Notice] {sharing['prompt']}")
        additional = "\n\n".join(blocks)
        return {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": additional,
            },
            "meta": {
                "llm_calls": amb["llm_calls"],
                "ambient_ms": amb["ambient_ms"],
                "injected_items": len(amb["items"]),
                "correction_captured": bool(corr.get("written")),
                "correction_scope": corr.get("scope_key") or corr_scope,
                **({"cross_agent_sharing": sharing} if sharing and sharing.get("needs_confirmation") else {}),
            },
        }

    if ev == "PostToolUse":
        tool_name = str(payload.get("tool_name") or "")
        tool_input = payload.get("tool_input") or {}
        tool_resp = payload.get("tool_response") or {}
        if isinstance(tool_resp, str):
            resp_text = tool_resp
            exit_code = payload.get("exit_code")
        else:
            resp_text = str(tool_resp.get("stdout") or "") + "\n" + str(tool_resp.get("stderr") or tool_resp.get("output") or "")
            exit_code = tool_resp.get("exit_code", tool_resp.get("exitCode", payload.get("exit_code")))

        if tool_name in {"Write", "Edit", "MultiEdit"}:
            fpath = tool_input.get("file_path") or tool_input.get("path") or ""
            rel = _relativize(fpath, root)
            edited_syms = _extract_edited_symbols(root, rel, tool_input)
            res = engine.ingest_event(
                AgentEvent(
                    event_type="file_edit",
                    tool_name=tool_name,
                    text=str(tool_input.get("new_string") or tool_input.get("content") or "")[:240],
                    file_paths=(rel,) if rel else (),
                    symbols=tuple(edited_syms),
                ),
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                repo_id=eff_repo,
                repo_root=root,
                profile=profile,
            )
            return {"continue": True, "event": "PostToolUse", "result": res, "edited_symbols": edited_syms}

        cmd = str(tool_input.get("command") or "")
        combined = cmd + "\n" + resp_text
        trace_pairs = extract_traceback_symbols(combined)
        files = list(dict.fromkeys([*_safe_extract_files(combined), *(f for f, _ in trace_pairs if f)]))
        trace_syms = list(dict.fromkeys(s for _, s in trace_pairs if s))
        res = engine.ingest_event(
            AgentEvent(
                event_type="tool_result",
                tool_name=tool_name or "Bash",
                command=cmd,
                exit_code=int(exit_code) if exit_code is not None else None,
                text=resp_text.strip(),
                file_paths=tuple(files),
                symbols=tuple(trace_syms),
            ),
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
            repo_id=eff_repo,
            repo_root=root,
            profile=profile,
        )
        return {"continue": True, "event": "PostToolUse", "result": res}

    if ev == "Stop":
        drift = engine.verify_anchors(repo_root=root, user_id=user_id, agent_id=agent_id, repo_id=eff_repo)
        return {"continue": True, "event": "Stop", "stale_check": drift}

    return {"continue": True, "event": ev, "ignored": True}


def _relativize(path_str: str, repo_root: Path | None) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if repo_root is not None and p.is_absolute():
        try:
            return normalize_rel_path(p.resolve().relative_to(repo_root.resolve()))
        except ValueError:
            return ""
    try:
        return normalize_rel_path(path_str)
    except ValueError:
        return ""


def _init_host_sharing_state(
    db_file: Path,
    *,
    user_id: str,
    agent_id: str,
    repo_id: str,
    isolate_host: bool,
    profile: str,
) -> dict[str, Any]:
    db_file.parent.mkdir(parents=True, exist_ok=True)
    engine = UnifiedMemoryEngine(db_file, profile=profile)
    with closing(engine):
        if isolate_host:
            return engine.set_agent_sharing("isolate", user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        status = engine.check_cross_agent_sharing(user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        if status.get("needs_confirmation"):
            return status
        if status.get("mode") == "single_agent":
            return engine.set_agent_sharing("share", user_id=user_id, agent_id=agent_id, repo_id=repo_id)
        return status


def install_claude_code(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    agent_id: str = "claude-code",
    profile: str = "coding",
    repo_id: str | None = None,
    isolate_host: bool = False,
    command: str = "agentmem-core",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Install/merge agentmem-core MCP server and hooks into a Claude Code (cc) workspace."""
    root = Path(repo_root).resolve()
    eff_repo = repo_id or _default_repo_id(root)
    eff_db_path = Path(db_path).resolve() if db_path else _default_db_path(root, agent_id=agent_id, isolate_host=isolate_host)
    mcp_path = root / ".mcp.json"
    hooks_path = root / ".claude" / "settings.local.json"

    mcp_fragment = render_claude_code_mcp_config(
        root,
        db_path=eff_db_path,
        user_id=user_id,
        agent_id=agent_id,
        profile=profile,
        repo_id=eff_repo,
        isolate_host=isolate_host,
        command=command,
    )
    hooks_fragment = render_claude_code_hooks_config(
        root,
        db_path=eff_db_path,
        user_id=user_id,
        agent_id=agent_id,
        profile=profile,
        repo_id=eff_repo,
        isolate_host=isolate_host,
        command=command,
    )

    merged_mcp: dict[str, Any] = {}
    if mcp_path.is_file():
        merged_mcp = json.loads(mcp_path.read_text(encoding="utf-8"))
    merged_mcp.setdefault("mcpServers", {}).update(mcp_fragment["mcpServers"])

    merged_hooks: dict[str, Any] = {}
    if hooks_path.is_file():
        merged_hooks = json.loads(hooks_path.read_text(encoding="utf-8"))
    hooks_section = merged_hooks.setdefault("hooks", {})
    for ev_name, new_entries in hooks_fragment["hooks"].items():
        hooks_section[ev_name] = _merge_hook_entries(hooks_section.get(ev_name), new_entries)

    sharing_status: dict[str, Any] | None = None
    if not dry_run:
        mcp_path.write_text(json.dumps(merged_mcp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        hooks_path.parent.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(json.dumps(merged_hooks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        sharing_status = _init_host_sharing_state(
            eff_db_path,
            user_id=user_id,
            agent_id=agent_id,
            repo_id=eff_repo,
            isolate_host=isolate_host,
            profile=profile,
        )

    return {
        "host": "claude-code",
        "agent_id": agent_id,
        "isolate_host": isolate_host,
        "db_path": str(eff_db_path),
        "dry_run": dry_run,
        "files": [str(mcp_path), str(hooks_path)],
        "mcp_config": merged_mcp,
        "hooks_config": merged_hooks,
        **({"cross_agent_sharing": sharing_status} if sharing_status is not None else {}),
    }
