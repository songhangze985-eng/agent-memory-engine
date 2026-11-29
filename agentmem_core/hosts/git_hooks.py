"""Non-destructive Git hook installer (post-checkout / post-merge) for automatic C1 anchor staleness verification."""
from __future__ import annotations

import os
import shlex
import stat
from pathlib import Path
from typing import Any

_HOOK_START = "# >>> agentmem-core hook >>>"
_HOOK_END = "# <<< agentmem-core hook <<<"
DEFAULT_GIT_HOOKS = ("post-checkout", "post-merge")


def _resolve_git_hooks_dir(repo_root: Path) -> Path:
    git_entry = repo_root / ".git"
    if git_entry.is_dir():
        return git_entry / "hooks"
    if git_entry.is_file():
        # Git worktree / submodule pointer: "gitdir: /path/to/gitdir"
        content = git_entry.read_text(encoding="utf-8", errors="replace").strip()
        if content.lower().startswith("gitdir:"):
            target = content.split(":", 1)[1].strip()
            gdir = Path(target)
            if not gdir.is_absolute():
                gdir = (repo_root / gdir).resolve()
            return gdir / "hooks"
    raise ValueError(f"{repo_root} is not a Git repository (missing .git)")


def _render_hook_block(
    *,
    repo_root: Path,
    db_path: Path,
    user_id: str,
    repo_id: str,
    command: str,
    hook_name: str,
) -> str:
    cmd = (
        f"{command} --db-url {shlex.quote(str(db_path))} verify-anchors "
        f"--repo-root {shlex.quote(str(repo_root))} "
        f"--user-id {shlex.quote(user_id)} "
        f"--repo-id {shlex.quote(repo_id)} --all-agents"
    )
    return (
        f"{_HOOK_START}\n"
        f"# Triggered on git {hook_name} to flag drifted C1 code anchors as stale\n"
        f"{cmd} >/dev/null 2>&1 || true\n"
        f"{_HOOK_END}"
    )


def _merge_shell_hook(existing: str | None, block: str) -> str:
    if not existing or not existing.strip():
        return f"#!/bin/sh\n{block}\n"
    text = existing
    if _HOOK_START in text and _HOOK_END in text:
        before, rest = text.split(_HOOK_START, 1)
        _, after = rest.split(_HOOK_END, 1)
        merged = before.rstrip("\n") + "\n" + block + after
        return merged if merged.endswith("\n") else merged + "\n"
    if not text.endswith("\n"):
        text += "\n"
    return text + "\n" + block + "\n"


def install_git_hooks(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    user_id: str = "default",
    repo_id: str | None = None,
    command: str = "agentmem-core",
    hooks: tuple[str, ...] = DEFAULT_GIT_HOOKS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Install/update non-destructive Git hooks (``post-checkout``, ``post-merge``) to verify C1 anchors."""
    root = Path(repo_root).resolve()
    hooks_dir = _resolve_git_hooks_dir(root)
    eff_db = Path(db_path).resolve() if db_path else (root / ".agentmem" / "memory.db")
    eff_repo = repo_id or (root.name or "repo")

    installed: dict[str, str] = {}
    if not dry_run:
        hooks_dir.mkdir(parents=True, exist_ok=True)
    for hook_name in hooks:
        hpath = hooks_dir / hook_name
        existing = hpath.read_text(encoding="utf-8", errors="replace") if hpath.is_file() else None
        block = _render_hook_block(
            repo_root=root,
            db_path=eff_db,
            user_id=user_id,
            repo_id=eff_repo,
            command=command,
            hook_name=hook_name,
        )
        merged = _merge_shell_hook(existing, block)
        installed[hook_name] = str(hpath)
        if not dry_run:
            hpath.write_text(merged, encoding="utf-8")
            mode = hpath.stat().st_mode
            os.chmod(hpath, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return {
        "repo_root": str(root),
        "db_path": str(eff_db),
        "repo_id": eff_repo,
        "hooks_dir": str(hooks_dir),
        "hooks": installed,
        "dry_run": dry_run,
    }
