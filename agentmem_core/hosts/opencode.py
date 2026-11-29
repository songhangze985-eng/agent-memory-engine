"""OpenCode & generic MCP host configuration generator."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agentmem_core.hosts.claude_code import _init_host_sharing_state


def _default_repo_id(repo_root: Path) -> str:
    return repo_root.resolve().name or "repo"


def _default_db_path(repo_root: Path, *, agent_id: str = "opencode", isolate_host: bool = False) -> Path:
    base = repo_root.resolve() / ".agentmem"
    if isolate_host:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", agent_id).strip("_") or "opencode"
        return base / f"memory.{safe}.db"
    return base / "memory.db"


def render_opencode_config(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    agent_id: str = "opencode",
    profile: str = "coding",
    repo_id: str | None = None,
    isolate_host: bool = False,
    command: str = "agentmem-core",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    eff_db = str(Path(db_path).resolve()) if db_path else str(_default_db_path(root, agent_id=agent_id, isolate_host=isolate_host))
    eff_repo = repo_id or _default_repo_id(root)
    return {
        "mcp": {
            "agentmem": {
                "type": "local",
                "command": [
                    command,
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
                "enabled": True,
            }
        }
    }


def install_opencode(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    agent_id: str = "opencode",
    profile: str = "coding",
    repo_id: str | None = None,
    isolate_host: bool = False,
    command: str = "agentmem-core",
    dry_run: bool = False,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    eff_repo = repo_id or _default_repo_id(root)
    eff_db_path = Path(db_path).resolve() if db_path else _default_db_path(root, agent_id=agent_id, isolate_host=isolate_host)
    cfg_path = root / "opencode.json"
    frag = render_opencode_config(
        root,
        db_path=eff_db_path,
        user_id=user_id,
        agent_id=agent_id,
        profile=profile,
        repo_id=eff_repo,
        isolate_host=isolate_host,
        command=command,
    )
    merged: dict[str, Any] = {}
    if cfg_path.is_file():
        merged = json.loads(cfg_path.read_text(encoding="utf-8"))
    merged.setdefault("mcp", {}).update(frag["mcp"])
    sharing_status: dict[str, Any] | None = None
    if not dry_run:
        cfg_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        sharing_status = _init_host_sharing_state(
            eff_db_path,
            user_id=user_id,
            agent_id=agent_id,
            repo_id=eff_repo,
            isolate_host=isolate_host,
            profile=profile,
        )
    return {
        "host": "opencode",
        "agent_id": agent_id,
        "isolate_host": isolate_host,
        "db_path": str(eff_db_path),
        "dry_run": dry_run,
        "files": [str(cfg_path)],
        "config": merged,
        **({"cross_agent_sharing": sharing_status} if sharing_status is not None else {}),
    }
