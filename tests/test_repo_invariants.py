"""Executable contract tests enforcing all repository invariants (replacing prose rules)."""
from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pytest

from agentmem_core.conversation_decisions import Decision, DecisionResult, DecisionTool, ToolScope
from scripts.lint_repo_invariants import run_linter

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_invariant_linter_passes_code_and_prompt_checks():
    violations = run_linter(REPO_ROOT, check_docs=False)
    assert violations == [], f"Repository invariant violations:\n" + "\n".join(violations)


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
