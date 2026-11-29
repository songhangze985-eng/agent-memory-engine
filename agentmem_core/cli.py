"""Command line entry points for local memory, MCP, host hooks, and HTTP serving."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import sys

from agentmem_core.core import UnifiedMemoryEngine
from agentmem_core.storage.base import RecallFilter
from agentmem_core.tools import _timestamp
from agentmem_core.vfs import VFSMemoryEngine


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agentmem-core")
    parser.add_argument("--db-url", help="SQLite, LanceDB, or PostgreSQL DSN (AGENTMEM_CORE_DB_URL / MEMENGINE_DB_URL)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db")
    commands.add_parser("health")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    mcp_cmd = commands.add_parser("mcp-serve", help="Run JSON-RPC 2.0 stdio MCP server for Claude Code, Codex, OpenCode & MCP clients")
    mcp_cmd.add_argument("--profile", default="coding")
    mcp_cmd.add_argument("--user-id", default="default")
    mcp_cmd.add_argument("--agent-id", default="default")
    mcp_cmd.add_argument("--session-id", default=None)
    mcp_cmd.add_argument("--repo-id", default=None)
    mcp_cmd.add_argument("--project-id", default=None)
    mcp_cmd.add_argument("--repo-root", default=None)

    amb_cmd = commands.add_parser("ambient", help="Run zero-LLM millisecond ambient context assembly")
    amb_cmd.add_argument("query", nargs="?", default="")
    amb_cmd.add_argument("--file", action="append", dest="active_files", default=[])
    amb_cmd.add_argument("--symbol", action="append", dest="active_symbols", default=[])
    amb_cmd.add_argument("--error", dest="error_text", default="")
    amb_cmd.add_argument("--profile", default="coding")
    amb_cmd.add_argument("--user-id", default="default")
    amb_cmd.add_argument("--agent-id", default="default")
    amb_cmd.add_argument("--repo-id", default=None)
    amb_cmd.add_argument("--project-id", default=None)
    amb_cmd.add_argument("--token-budget", type=int, default=None)

    verify_cmd = commands.add_parser("verify-anchors", help="Verify C1 code anchors against workspace & git HEAD and flag drifted rules stale")
    verify_cmd.add_argument("--repo-root", default=".")
    verify_cmd.add_argument("--changed-file", action="append", dest="changed_files", default=[])
    verify_cmd.add_argument("--user-id", default="default")
    verify_cmd.add_argument("--agent-id", default="default")
    verify_cmd.add_argument("--repo-id", default=None)
    verify_cmd.add_argument("--fact-id", default=None)
    verify_cmd.add_argument("--all-agents", action="store_true")
    verify_cmd.add_argument("--profile", default="coding")

    mig_cmd = commands.add_parser("migrate-v1", help="Migrate a legacy v1 (27-table) SQLite database into a clean 6+1 Raw-First database")
    mig_cmd.add_argument("source_db", help="Path to legacy v1 SQLite database")
    mig_cmd.add_argument("target_db", help="Target path or URI for migrated 6+1 Raw-First database")

    host_cmd = commands.add_parser("host", help="Install, configure sharing, or handle hooks for general-purpose coding hosts (claude-code/cc, codex, opencode)")
    host_sub = host_cmd.add_subparsers(dest="host_action", required=True)
    host_install = host_sub.add_parser("install")
    host_install.add_argument("host_name", choices=("claude-code", "cc", "codex", "opencode"))
    host_install.add_argument("--repo-root", default=".")
    host_install.add_argument("--user-id", default="default")
    host_install.add_argument("--agent-id", default=None)
    host_install.add_argument("--profile", default="coding")
    host_install.add_argument("--repo-id", default=None)
    host_install.add_argument("--isolate-host", action="store_true", help="Isolate this host into its own per-agent_id DB and policy")
    host_install.add_argument("--with-git-hooks", action="store_true", help="Also install non-destructive git post-checkout and post-merge C1 anchor hooks")
    host_install.add_argument("--dry-run", action="store_true")

    host_git = host_sub.add_parser("install-git-hooks", help="Install non-destructive git post-checkout/post-merge anchor verification hooks")
    host_git.add_argument("--repo-root", default=".")
    host_git.add_argument("--user-id", default="default")
    host_git.add_argument("--repo-id", default=None)
    host_git.add_argument("--command", default="agentmem-core")
    host_git.add_argument("--dry-run", action="store_true")

    host_hook = host_sub.add_parser("hook")
    host_hook.add_argument("host_name", choices=("claude-code", "cc", "codex"))
    host_hook.add_argument("event_name")
    host_hook.add_argument("--repo-root", default=None)
    host_hook.add_argument("--user-id", default="default")
    host_hook.add_argument("--agent-id", default=None)
    host_hook.add_argument("--profile", default="coding")
    host_hook.add_argument("--repo-id", default=None)
    host_hook.add_argument("--payload", default=None, help="Optional JSON payload string (reads stdin if omitted)")

    host_sharing = host_sub.add_parser("sharing", help="Inspect or confirm cross-agent memory sharing ('share' or 'isolate')")
    host_sharing.add_argument("--user-id", default="default")
    host_sharing.add_argument("--agent-id", required=True)
    host_sharing.add_argument("--repo-id", default=None)
    host_sharing.add_argument("--mode", choices=("share", "isolate"), default=None)
    host_sharing.add_argument("--profile", default="coding")

    vfs_cmd = commands.add_parser("vfs", help="v2 Virtual Filesystem memory engine commands")
    vfs_cmd.add_argument("--transcript-dir", help="Optional L0 chunked transcript directory")
    vfs_cmd.add_argument("--user-id", default="default")
    vfs_cmd.add_argument("--agent-id", default="default")
    vfs_sub = vfs_cmd.add_subparsers(dest="vfs_action", required=True)
    vfs_sub.add_parser("health")
    vfs_tree = vfs_sub.add_parser("tree")
    vfs_tree.add_argument("--path", default="/")
    vfs_tree.add_argument("--layer", choices=("L1", "L2", "L3"), default="L2")
    vfs_read = vfs_sub.add_parser("read-note")
    vfs_read.add_argument("path")
    vfs_rule = vfs_sub.add_parser("write-rule")
    vfs_rule.add_argument("path")
    vfs_rule.add_argument("--title", required=True)
    vfs_rule.add_argument("--trigger", required=True)
    vfs_rule.add_argument("--action", required=True)
    vfs_rule.add_argument("--verification", default="")
    vfs_rule.add_argument("--always-active", action="store_true")
    vfs_search = vfs_sub.add_parser("search")
    vfs_search.add_argument("query")
    vfs_search.add_argument("--top-k", type=int, default=8)
    vfs_search.add_argument("--verified-only", action="store_true")
    vfs_ctx = vfs_sub.add_parser("context")
    vfs_ctx.add_argument("query")
    vfs_ctx.add_argument("--token-budget", type=int, default=2048)
    vfs_ctx.add_argument("--disclosure", choices=("progressive", "full"), default="progressive")
    vfs_compact = vfs_sub.add_parser("compact")
    vfs_compact.add_argument("dir_path")

    for name in ("retain", "recall", "reflect"):
        command = commands.add_parser(name)
        command.add_argument("--user-id", default="default")
        command.add_argument("--agent-id", default="default")
        command.add_argument("--profile", default="conversational")
        if name != "reflect":
            command.add_argument("--session-id")
        if name == "retain":
            command.add_argument("text")
            command.add_argument("--ttl-seconds", type=float)
            command.add_argument("--role", default="user")
            command.add_argument("--mention-time")
            command.add_argument("--speaker")
            command.add_argument("--no-redact-secrets", action="store_true")
        elif name == "recall":
            command.add_argument("query")
            command.add_argument("--mode", choices=("single_query", "reconstructive"), default="single_query")
            command.add_argument("--scope", action="append", dest="scopes")
            command.add_argument("--top-k", type=int)
            command.add_argument("--reference-time")
            command.add_argument("--packing-mode", choices=("token_budget", "top_k"))
            command.add_argument("--token-budget", type=int)
            command.add_argument("--include-cold", action="store_true")
        else:
            command.add_argument("--force", action="store_true")
            command.add_argument("--query")
            command.add_argument("--reference-time")

    args = vars(parser.parse_args(argv))
    command, db_url = args.pop("command"), args.pop("db_url")

    if command == "serve":
        try:
            import uvicorn
            from agentmem_core.server import create_app
        except ImportError:
            parser.error("serve requires pip install 'agentmem-core[server]'")
        uvicorn.run(create_app(db_url=db_url), **args)
        return 0

    if command == "mcp-serve":
        from agentmem_core.adapters.mcp_server import run_mcp_stdio

        return run_mcp_stdio(db_url=db_url, **args)

    if command == "ambient":
        engine = UnifiedMemoryEngine(db_url=db_url, profile=args["profile"])
        with closing(engine):
            result = engine.ambient_context(**args)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    if command == "verify-anchors":
        engine = UnifiedMemoryEngine(db_url=db_url, profile=args["profile"])
        with closing(engine):
            result = engine.verify_anchors(
                repo_root=args["repo_root"],
                changed_files=args["changed_files"] or None,
                user_id=args["user_id"],
                agent_id=args["agent_id"],
                repo_id=args["repo_id"],
                fact_id=args["fact_id"],
                all_agents=args["all_agents"],
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    if command == "migrate-v1":
        from agentmem_core.migration import migrate_v1_to_raw_first

        result = migrate_v1_to_raw_first(args["source_db"], args["target_db"])
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    if command == "host":
        from agentmem_core.hosts import handle_host_hook, install_git_hooks, install_host

        action = args.pop("host_action")
        if action == "install-git-hooks":
            result = install_git_hooks(
                args["repo_root"],
                db_path=db_url,
                user_id=args["user_id"],
                repo_id=args["repo_id"],
                command=args["command"],
                dry_run=args["dry_run"],
            )
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
            return 0
        if action == "sharing":
            engine = UnifiedMemoryEngine(db_url=db_url, profile=args["profile"])
            with closing(engine):
                if args["mode"] is not None:
                    result = engine.set_agent_sharing(
                        args["mode"],
                        user_id=args["user_id"],
                        agent_id=args["agent_id"],
                        repo_id=args["repo_id"],
                    )
                else:
                    result = engine.check_cross_agent_sharing(
                        user_id=args["user_id"],
                        agent_id=args["agent_id"],
                        repo_id=args["repo_id"],
                    )
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
            return 0

        host_name = args.pop("host_name")
        if action == "install":
            result = install_host(
                host_name,
                args["repo_root"],
                db_path=db_url,
                user_id=args["user_id"],
                agent_id=args["agent_id"],
                profile=args["profile"],
                repo_id=args["repo_id"],
                isolate_host=args["isolate_host"],
                with_git_hooks=args["with_git_hooks"],
                dry_run=args["dry_run"],
            )
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
            return 0
        raw_payload = args["payload"]
        if raw_payload is None:
            raw_payload = sys.stdin.read() if not sys.stdin.isatty() else "{}"
        payload = json.loads(raw_payload) if raw_payload.strip() else {}
        engine = UnifiedMemoryEngine(db_url=db_url, profile=args["profile"])
        with closing(engine):
            result = handle_host_hook(
                host_name,
                args["event_name"],
                payload,
                engine,
                user_id=args["user_id"],
                agent_id=args["agent_id"],
                repo_id=args["repo_id"],
                repo_root=args["repo_root"],
                profile=args["profile"],
            )
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    if command == "vfs":
        action = args.pop("vfs_action")
        transcript_dir = args.pop("transcript_dir")
        scope = {"user_id": args.pop("user_id"), "agent_id": args.pop("agent_id")}
        try:
            vfs = VFSMemoryEngine(db_url=db_url, transcript_dir=transcript_dir)
            with closing(vfs):
                if action == "health":
                    result = vfs.store.health_check()
                elif action == "tree":
                    result = {"outline": vfs.tree_outline(path=args["path"], layer=args["layer"], **scope)}
                elif action == "read-note":
                    result = vfs.read_note(args["path"], **scope)
                elif action == "write-rule":
                    result = vfs.write_rule(
                        args["path"], title=args["title"], trigger_condition=args["trigger"],
                        action=args["action"], verification_result=args["verification"],
                        always_active=args["always_active"], **scope,
                    )
                elif action == "search":
                    result = vfs.search(args["query"], top_k=args["top_k"], verified_only=args["verified_only"], **scope)
                elif action == "context":
                    result = vfs.build_context(args["query"], token_budget=args["token_budget"], disclosure=args["disclosure"], **scope)
                else:
                    result = vfs.compact_directory(args["dir_path"], **scope)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0

    try:
        profile = args.pop("profile", "conversational")
        engine = UnifiedMemoryEngine(db_url=db_url, profile=profile)
        with closing(engine):
            if command in {"health", "init-db"}:
                result = engine.health_check()
            elif command == "retain":
                args["session_id"] = args["session_id"] or "default"
                no_redact = bool(args.pop("no_redact_secrets", False))
                result = engine.ingest_turn(redact_secrets=not no_redact, **args)
            elif command == "recall":
                scopes = args.pop("scopes", None)
                ref_ts = _timestamp(args.pop("reference_time", None))
                tok_budget = args.pop("token_budget", None)
                flt = RecallFilter(scopes=tuple(scopes)) if scopes else None
                result = engine.recall(
                    args.pop("query"),
                    reference_time=ref_ts,
                    token_budget=2048 if tok_budget is None else tok_budget,
                    filters=flt,
                    **args,
                )
            else:
                query = args.pop("query")
                reference = _timestamp(args.pop("reference_time", None))
                force = args.pop("force")
                result = (
                    engine.reflect(query, reference_time=reference, **args)
                    if query
                    else engine.maintain(force=force, timestamp=reference, **args)
                )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
