"""Regression tests addressing all findings from the 8c64b0d static & architectural review."""
from __future__ import annotations

import json

import pytest

from agentmem_core.chrono import date_iso, parse_session_clock
from agentmem_core.core import ScopeChain, UnifiedMemoryEngine
from agentmem_core.core.supersede import resolve_relative_occurrence_span


# ---- 1. High Priority: Scoped Version Chains (No Cross-Project Overwrite) ----

def test_scoped_slot_supersede_isolates_projects_and_resolves_inheritance_at_read_time():
    engine = UnifiedMemoryEngine(":memory:")
    try:
        t1 = parse_session_clock("2026-01-10")
        t2 = parse_session_clock("2026-02-10")
        t3 = parse_session_clock("2026-03-10")

        # User-level baseline budget
        r_user = engine.ingest_turn(
            "封面预算改为 3000",
            user_id="alice",
            scope_key="user:alice",
            timestamp=t1,
            session_id="s0",
        )
        # Project Alpha sets its own 封面预算
        r_alpha_1 = engine.ingest_turn(
            "封面预算改为 5000",
            user_id="alice",
            project_id="alpha",
            scope_key="project:alpha",
            timestamp=t1 + 60,
            session_id="s1",
        )
        # Project Beta sets its own 封面预算 — MUST NOT supersede Project Alpha or User baseline!
        r_beta_1 = engine.ingest_turn(
            "封面预算改为 8000",
            user_id="alice",
            project_id="beta",
            scope_key="project:beta",
            timestamp=t2,
            session_id="s2",
        )
        assert r_beta_1["superseded_fact_ids"] == []

        # Project Alpha updates its own 封面预算 -> supersedes ONLY Alpha's earlier turn
        r_alpha_2 = engine.ingest_turn(
            "封面预算改为 6000",
            user_id="alice",
            project_id="alpha",
            scope_key="project:alpha",
            timestamp=t3,
            session_id="s3",
        )
        assert r_alpha_2["superseded_fact_ids"] == [f"turn:{r_alpha_1['turn_id']}"]

        # Verify DB statuses directly
        rows = {
            int(r["turn_id"]): (r["scope_key"], r["status"], r["superseded_by"])
            for r in engine.store.conn.execute("SELECT turn_id, scope_key, status, superseded_by FROM raw_turns").fetchall()
        }
        assert rows[r_user["turn_id"]] == ("user:alice", "active", None)
        assert rows[r_alpha_1["turn_id"]] == ("project:alpha", "superseded", r_alpha_2["turn_id"])
        assert rows[r_alpha_2["turn_id"]] == ("project:alpha", "active", None)
        assert rows[r_beta_1["turn_id"]] == ("project:beta", "active", None)

        # Read-time cross-scope precedence: Alpha sees 6000 (overrides user:alice), Beta sees 8000, Gamma inherits 3000
        ans_alpha = engine.answer(
            "现在封面预算是多少？",
            user_id="alice",
            scope_chain=ScopeChain(("project:alpha", "user:alice", "global")),
            reference_time=t3 + 3600,
        )
        assert "6000" in ans_alpha["response"] and "8000" not in ans_alpha["response"]

        ans_beta = engine.answer(
            "现在封面预算是多少？",
            user_id="alice",
            scope_chain=ScopeChain(("project:beta", "user:alice", "global")),
            reference_time=t3 + 3600,
        )
        assert "8000" in ans_beta["response"] and "6000" not in ans_beta["response"]

        ans_gamma = engine.answer(
            "现在封面预算是多少？",
            user_id="alice",
            scope_chain=ScopeChain(("project:gamma", "user:alice", "global")),
            reference_time=t3 + 3600,
        )
        assert "3000" in ans_gamma["response"]
    finally:
        engine.close()


# ---- 2. High Priority: Out-of-Order Historical Backfill + Calendar-Accurate Relative Dates ----

def test_out_of_order_historical_backfill_stitches_full_version_chain_and_as_of():
    engine = UnifiedMemoryEngine(":memory:")
    try:
        t_jan = parse_session_clock("2026-01-01")
        t_mar = parse_session_clock("2026-03-01")
        t_may = parse_session_clock("2026-05-01")
        t_now = parse_session_clock("2026-06-01")

        # 1. Ingest newest record FIRST (May: 8000)
        r_may = engine.ingest_turn("封面预算改为 8000", scope_key="project:alpha", timestamp=t_may, session_id="s_may")
        # 2. Backfill oldest record SECOND (Jan: 3000) -> must immediately stitch behind May!
        r_jan = engine.ingest_turn("封面预算改为 3000", scope_key="project:alpha", timestamp=t_jan, session_id="s_jan")
        assert r_jan["historical_backfill"] is True
        assert r_jan["superseded_by"] == f"turn:{r_may['turn_id']}"

        # 3. Backfill middle record THIRD (Mar: 5000) -> must re-stitch Jan -> Mar -> May!
        r_mar = engine.ingest_turn("封面预算改为 5000", scope_key="project:alpha", timestamp=t_mar, session_id="s_mar")
        assert r_mar["historical_backfill"] is True
        assert r_mar["superseded_by"] == f"turn:{r_may['turn_id']}"

        state = {
            int(r["turn_id"]): (r["status"], r["valid_until"], r["superseded_by"])
            for r in engine.store.conn.execute("SELECT turn_id, status, valid_until, superseded_by FROM raw_turns").fetchall()
        }
        assert state[r_jan["turn_id"]] == ("superseded", t_mar, r_mar["turn_id"])
        assert state[r_mar["turn_id"]] == ("superseded", t_may, r_may["turn_id"])
        assert state[r_may["turn_id"]] == ("active", None, None)

        # Point-in-time historical queries ("当时是什么") AND current query ("现在是什么")
        chain = ScopeChain(("project:alpha", "global"))
        q_feb = engine.answer("截至2026年2月1日，封面预算是多少？", scope_chain=chain, reference_time=t_now)
        assert "3000" in q_feb["response"] and "8000" not in q_feb["response"]

        q_apr = engine.answer("2026年4月1日当时封面预算是多少？", scope_chain=chain, reference_time=t_now)
        assert "5000" in q_apr["response"] and "8000" not in q_apr["response"]

        q_cur = engine.answer("现在封面预算是多少？", scope_chain=chain, reference_time=t_now)
        assert "8000" in q_cur["response"]
    finally:
        engine.close()


def test_calendar_accurate_relative_date_intervals():
    # On Sunday 2026-03-01, "last month / 上个月" MUST be Feb 1..28 (NOT Jan 30 via -30 days!)
    mar1 = parse_session_clock("2026-03-01")
    sp_lm = resolve_relative_occurrence_span("上个月我们调整了方案", mar1)
    assert sp_lm is not None
    assert sp_lm.precision == "month"
    assert sp_lm.iso_start == "2026-02-01"
    assert sp_lm.iso_end == "2026-02-28"

    # On Wednesday 2026-03-11, "last week / 上周" MUST be ISO Mon 2026-03-02 .. Sun 2026-03-08
    mar11 = parse_session_clock("2026-03-11")
    sp_lw = resolve_relative_occurrence_span("We finished the audit last week.", mar11)
    assert sp_lw is not None
    assert sp_lw.precision == "week"
    assert sp_lw.iso_start == "2026-03-02"
    assert sp_lw.iso_end == "2026-03-08"

    # Calendar month subtraction clamps 2026-03-31 minus 1 month -> 2026-02-28
    mar31 = parse_session_clock("2026-03-31")
    sp_1m = resolve_relative_occurrence_span("I started 1 month ago.", mar31)
    assert sp_1m is not None
    assert sp_1m.iso_start == "2026-02-28"

    # "去年 / last year" -> Jan 1 .. Dec 31 of 2025
    sp_ly = resolve_relative_occurrence_span("去年去了京都", mar11)
    assert sp_ly is not None
    assert sp_ly.precision == "year"
    assert sp_ly.iso_start == "2025-01-01"
    assert sp_ly.iso_end == "2025-12-31"

    # Stored raw_turns preserves both occurrence_start and occurrence_end for interval queries
    engine = UnifiedMemoryEngine(":memory:")
    try:
        res = engine.ingest_turn("上个月我们把封面预算改为 5000", timestamp=mar1, mention_time=mar1)
        assert date_iso(res["occurrence_start"]) == "2026-02-01"
        assert date_iso(res["occurrence_end"]) == "2026-02-28"
    finally:
        engine.close()


# ---- 3. Medium Priority: Strict Hard Token Budget & Pluggable Target Tokenizer ----

def test_hard_token_budget_enforced_with_custom_tokenizer():
    def word_plus_newline_tokenizer(text: str) -> int:
        return len(text.split()) + text.count("\n")

    engine = UnifiedMemoryEngine(":memory:", token_counter=word_plus_newline_tokenizer)
    try:
        for i in range(5):
            engine.ingest_rule(
                f"/strategies/pool_{i}.md",
                title=f"Pool Strategy {i} with detailed configuration guidance",
                trigger_condition=f"When service {i} saturates database connections",
                action=f"Set max_pool_size=20 and enable idle timeout for service {i}",
                verification_result="P95 latency reduced 35%",
                always_active=(i == 0),
            )
            engine.ingest_turn(
                f"Turn {i}: production database pooling notes and incident review details for service {i}. " * 5,
                timestamp=1_700_000_000.0 + i * 60.0,
            )

        for disclosure in ("full", "progressive"):
            for budget in (0, 8, 24, 64, 128, 256):
                ctx = engine.build_context(
                    "database pooling incident",
                    profile="coding",
                    disclosure=disclosure,
                    token_budget=budget,
                )
                pfx = ctx["system_prefix"]
                dyn = ctx["dynamic_memory"]
                combined = f"{pfx}\n\n{dyn}" if (pfx and dyn) else (pfx or dyn)
                actual = word_plus_newline_tokenizer(combined) if combined else 0
                assert actual <= budget, f"Budget overflow ({disclosure}, budget={budget}): actual={actual}"
                assert ctx["token_breakdown"]["total"] == actual
                assert ctx["token_breakdown"]["budget"] == budget
                assert ctx["token_breakdown"]["budget_enforced"] is True
                assert ctx["token_breakdown"]["tokenizer"] == "word_plus_newline_tokenizer"
    finally:
        engine.close()


# ---- 4. Deployment Red Line: HTTP Principal-to-Tenant Authorization Binding ----

def test_http_tenant_token_binding_blocks_cross_tenant_access(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from agentmem_core.server import create_app

    monkeypatch.setenv(
        "AGENTMEM_CORE_TENANT_TOKENS",
        json.dumps({
            "tok-alice": {"principal_id": "alice-svc", "user_ids": ["alice"], "agent_ids": ["coder"]},
            "tok-bob": {"principal_id": "bob-svc", "user_ids": ["bob"]},
        }),
    )
    app = create_app()
    with TestClient(app) as client:
        # Missing or wrong token -> 401
        assert client.get("/health").status_code == 401
        assert client.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401

        h_alice = {"Authorization": "Bearer tok-alice"}
        h_bob = {"Authorization": "Bearer tok-bob"}
        assert client.get("/health", headers=h_alice).json()["auth_mode"] == "tenant_bound"

        # Own tenant succeeds
        r_write = client.post(
            "/v2/memory/retain",
            headers=h_alice,
            json={"user_id": "alice", "agent_id": "coder", "text": "Alice private key policy."},
        )
        assert r_write.status_code == 200
        assert client.post(
            "/v2/memory/search",
            headers=h_alice,
            json={"user_id": "alice", "agent_id": "coder", "query": "key policy"},
        ).status_code == 200

        # Cross-tenant user_id, unauthorized agent_id, scope_chain smuggling, sharing escalation -> 403
        assert client.post(
            "/v2/memory/search",
            headers=h_alice,
            json={"user_id": "bob", "agent_id": "coder", "query": "key"},
        ).status_code == 403
        assert client.post(
            "/v2/memory/search",
            headers=h_alice,
            json={"user_id": "alice", "agent_id": "other-agent", "query": "key"},
        ).status_code == 403
        assert client.post(
            "/v2/memory/search",
            headers=h_alice,
            json={"user_id": "alice", "agent_id": "coder", "scope_chain": ["user:bob", "global"], "query": "key"},
        ).status_code == 403
        assert client.post(
            "/v2/memory/sharing",
            headers=h_alice,
            json={"user_id": "alice", "agent_id": "coder", "mode": "share"},
        ).status_code == 403

        # Legacy /v1/* and /v2/vfs/* routes also enforce tenant binding
        assert client.post(
            "/v1/recall",
            headers=h_bob,
            json={"user_id": "alice", "agent_id": "coder", "query": "key"},
        ).status_code == 403
        assert client.get("/v1/history/turn:1?user_id=alice&agent_id=coder", headers=h_bob).status_code == 403
        assert client.delete("/v1/memories/turn:1?user_id=alice&agent_id=coder", headers=h_bob).status_code == 403
        assert client.post(
            "/v2/vfs/search",
            headers=h_bob,
            json={"user_id": "alice", "agent_id": "coder", "query": "key"},
        ).status_code == 403


# ---- 5. Top Verification Priority: Unanswerable Abstention & Partial Answering ----

def test_abstention_on_missing_or_false_premise_evidence_and_partial_facets():
    engine = UnifiedMemoryEngine(":memory:")
    try:
        t0 = parse_session_clock("2024-03-01")
        engine.ingest_turn("By the way, my cat's name is Luna.", timestamp=t0, session_id="s1")
        engine.ingest_turn("I made a lemon cake for my niece's birthday party.", timestamp=t0 + 60, session_id="s2")
        engine.ingest_turn("I'm thinking of visiting South Korea next year.", timestamp=t0 + 120, session_id="s3")
        engine.ingest_turn("Tarin Vale used to be the coordinator for Moss Moor.", timestamp=t0 + 180, session_id="s4")
        engine.ingest_turn("For the Harbor Line commute I chose the book Ink Harbor.", timestamp=t0 + 240, session_id="s5")
        engine.ingest_turn("On the Harbor Line commute I compared a few options for podcasts.", timestamp=t0 + 300, session_id="s6")

        # Must abstain on missing/mismatched targets & unrealized plans & past-only state
        assert engine.answer("What is the name of my hamster?", reference_time=t0 + 3600)["abstained"] is True
        assert engine.answer("What did I bake for my uncle's birthday party?", reference_time=t0 + 3600)["abstained"] is True
        assert engine.answer("How long was I in Korea for?", reference_time=t0 + 3600)["abstained"] is True
        assert engine.answer("Who is the current coordinator for Moss Moor?", reference_time=t0 + 3600)["abstained"] is True

        # Must answer cleanly when real evidence exists
        ans_cat = engine.answer("What is the name of my cat?", reference_time=t0 + 3600)
        assert ans_cat["abstained"] is False and "Luna" in ans_cat["response"]

        # Must emit partial=True when only 1 of 2 coordinated facets has supporting evidence
        ans_part = engine.answer("Which book and which podcast did I choose for the Harbor Line commute?", reference_time=t0 + 3600)
        assert ans_part["abstained"] is False
        assert ans_part["partial"] is True
        assert "Ink Harbor" in ans_part["response"]
        assert len(ans_part["answered_facets"]) == 1
        assert len(ans_part["unanswered_facets"]) == 1
    finally:
        engine.close()
