"""Executable contract tests enforcing all repository invariants (replacing prose rules)."""
from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pytest

from agentmem_core.conversation_decisions import Decision, DecisionResult, DecisionTool, ToolScope
from scripts.lint_repo_invariants import run_linter

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_invariant_linter_passes_all_rules_including_docs():
    violations = run_linter(REPO_ROOT, check_docs=True)
    assert violations == [], "Repository invariant violations:\n" + "\n".join(violations)


def test_linter_catches_duplicate_definitions_and_runtime_state_leaks(tmp_path: Path):
    from scripts.lint_repo_invariants import (
        _check_e10_no_duplicate_definitions,
        _check_e11_runtime_state_encapsulation,
    )

    pkg = tmp_path / "agentmem_core" / "core"
    pkg.mkdir(parents=True)
    (pkg / "bad_dup.py").write_text(
        "class Foo:\n    def bar(self): return 1\n    def bar(self): return 2\n",
        encoding="utf-8",
    )
    (pkg / "bad_sql.py").write_text(
        "def read(db, lim):\n    db.execute('SELECT * FROM runtime_state')\n    return lim._NS\n",
        encoding="utf-8",
    )
    e10 = _check_e10_no_duplicate_definitions(tmp_path)
    assert any("Foo.bar" in v for v in e10), e10
    e11 = _check_e11_runtime_state_encapsulation(tmp_path)
    assert any("raw SQL on runtime_state" in v for v in e11), e11
    assert any("._NS" in v for v in e11), e11


def test_mcp_server_inject_defaults_is_spec_driven_and_respects_explicit_args():
    from agentmem_core.adapters.mcp_server import MCPServer
    from agentmem_core.adapters.registry import TOOL_SPECS_BY_NAME
    from agentmem_core.core.engine import UnifiedMemoryEngine

    engine = UnifiedMemoryEngine(":memory:")
    try:
        srv = MCPServer(
            engine,
            profile="coding",
            repo_id="repo-a",
            project_id="proj-a",
            repo_root="/tmp/repo-a",
        )
        for name, spec in TOOL_SPECS_BY_NAME.items():
            injected = srv._inject_defaults(name, {})
            for key, expected in (
                ("repo_id", "repo-a"),
                ("project_id", "proj-a"),
                ("repo_root", "/tmp/repo-a"),
            ):
                if key in spec.parameters:
                    assert injected[key] == expected, f"{name} missing injected {key}"
            if "profile" in spec.parameters and spec.parameters["profile"].get("default") is not None:
                assert injected["profile"] == "coding", f"{name} missing injected profile"

        # Caller-supplied values must never be overwritten
        explicit = srv._inject_defaults(
            "memory_build_context",
            {"query": "q", "profile": "conversational", "repo_id": "custom-repo"},
        )
        assert explicit["profile"] == "conversational"
        assert explicit["repo_id"] == "custom-repo"
        assert explicit["project_id"] == "proj-a"
    finally:
        engine.close()


def test_write_cost_limiter_inspect_usage_is_strictly_read_only():
    from agentmem_core.core.signals import WriteCostLimiter
    from agentmem_core.storage.raw_first import RawFirstStore

    store = RawFirstStore(":memory:")
    try:
        limiter = WriteCostLimiter(max_writes_per_window=3, window_seconds=60.0, store=store)
        limiter.record(user_id="u1", agent_id="a1", scope_key="repo:r1", fingerprint="fp-1", now=100.0)
        limiter.record(user_id="u1", agent_id="a1", scope_key="repo:r1", fingerprint="fp-2", now=110.0)

        changes_before = store.conn.total_changes
        usage_mid = limiter.inspect_usage(user_id="u1", agent_id="a1", scope_key="repo:r1", now=120.0)
        assert usage_mid == {"used": 2, "limit": 3, "window_seconds": 60}
        assert store.conn.total_changes == changes_before

        # Window expiration reflects accurately without mutating runtime_state
        usage_after = limiter.inspect_usage(user_id="u1", agent_id="a1", scope_key="repo:r1", now=165.0)
        assert usage_after == {"used": 1, "limit": 3, "window_seconds": 60}
        assert store.conn.total_changes == changes_before
    finally:
        store.close()


def test_conversation_context_rejects_bool_and_non_int_bounds():
    from agentmem_core.conversations import ConversationMemory
    from agentmem_core.storage.raw_first import RawFirstStore

    store = RawFirstStore(":memory:")
    try:
        mem = ConversationMemory(store)
        mem.put_role("alice", "bot", name="Bot")
        mem.put_conversation("alice", "c1", kind="private", agent_id="bot")
        for kwargs in (
            {"token_budget": True},
            {"token_budget": 100.5},
            {"recent_limit": True},
            {"recent_limit": False},
            {"recent_limit": 2.5},
        ):
            with pytest.raises(ValueError, match="invalid context size"):
                mem.context("alice", "c1", "bot", **kwargs)
    finally:
        store.close()


def test_memengine_compatibility_shim_emits_deprecation_and_resolves_unified_engine():
    import sys

    sys.modules.pop("memengine", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy = importlib.import_module("memengine")
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    from agentmem_core import UnifiedMemoryEngine

    assert legacy.UnifiedMemoryEngine is UnifiedMemoryEngine


def test_decision_tool_rejects_reserved_reason_codes_and_invalid_outcomes():
    for reserved in ("NO_CONFIRMED_EVIDENCE", "NO_TOOL_EVIDENCE", "UNCONFIRMED_CHANGE"):
        with pytest.raises(ValueError):
            DecisionTool(
                memory_key="review",
                extract=lambda s: s.strip() or None,
                run=lambda scope, subj: None,
                reasons={reserved: "bad"},
            )

    tool = DecisionTool(
        memory_key="review",
        extract=lambda s: s.strip() or None,
        run=lambda scope, subj: DecisionResult(Decision.ALLOW, "UNKNOWN_CODE"),
        reasons={"OK": "Approved"},
    )
    scope = ToolScope(owner_id="alice", conversation_id="c1", agent_id="bot")
    assert tool.evaluate(scope, None)["reason_code"] == "NO_CONFIRMED_EVIDENCE"
    with pytest.raises(ValueError, match="unknown reason code"):
        tool.evaluate(scope, "REV-1")


def test_workspace_http_routes_reject_unauthenticated_and_extra_fields():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from agentmem_core.server import create_app

    app = create_app(db_url=":memory:")
    with TestClient(app) as client:
        # Unauthenticated requests to /v3/workspaces/* must fail closed with 401
        resp = client.get("/v3/workspaces/alice/profile")
        assert resp.status_code == 401
        # Extra unexpected fields on Pydantic bodies must be rejected with 422
        resp_extra = client.put(
            "/v3/workspaces/alice/roles/bot",
            json={"name": "Bot", "unexpected_field": True},
        )
        assert resp_extra.status_code == 422
