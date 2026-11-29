"""Phase 1 regression & security tests: cross-process C2, MCP/Hook alignment, cross-agent consent,
PRAGMA data_version cache sync, UTF-8 MCP framing, cross-tenant forget(), path traversal & secret redaction.
"""
from __future__ import annotations

import io
import json
import os

import pytest

from agentmem_core import AgentEvent, CodeAnchor, UnifiedMemoryEngine, capture_anchor
from agentmem_core.adapters.mcp_server import MCPServer
from agentmem_core.cli import main as cli_main
from agentmem_core.hosts import handle_host_hook, install_host
from agentmem_core.redact import REDACTED_TOKEN, redact_secrets


def test_v1_cross_process_c2_fail_to_pass_and_persistent_rate_limiter(tmp_path):
    """Separate engine instances (simulating separate CLI hook subprocesses) share C2 fail->pass & G4 limiter."""
    repo = tmp_path / "svc"
    (repo / "src").mkdir(parents=True)
    target = repo / "src" / "db.py"
    target.write_text("BUSY_TIMEOUT = 0\n", encoding="utf-8")
    db_file = tmp_path / "hooks.db"

    # Subprocess 1: pytest fails
    rc1 = cli_main([
        "--db-url", str(db_file),
        "host", "hook", "cc", "PostToolUse",
        "--user-id", "alice", "--agent-id", "claude-code", "--repo-id", "svc", "--repo-root", str(repo),
        "--payload", json.dumps({
            "session_id": "sess-1",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest tests/test_db.py"},
            "tool_response": {"exit_code": 1, "stderr": "OperationalError: database is locked in src/db.py"},
        }),
    ])
    assert rc1 == 0

    # Subprocess 2: Edit src/db.py
    target.write_text("BUSY_TIMEOUT = 5000\n", encoding="utf-8")
    rc2 = cli_main([
        "--db-url", str(db_file),
        "host", "hook", "cc", "PostToolUse",
        "--user-id", "alice", "--agent-id", "claude-code", "--repo-id", "svc", "--repo-root", str(repo),
        "--payload", json.dumps({
            "session_id": "sess-1",
            "tool_name": "Edit",
            "tool_input": {"file_path": str(target), "new_string": "Set PRAGMA busy_timeout=5000 in src/db.py"},
        }),
    ])
    assert rc2 == 0

    # Subprocess 3: pytest passes -> MUST fire fail_to_pass from persisted runtime_state!
    rc3 = cli_main([
        "--db-url", str(db_file),
        "host", "hook", "cc", "PostToolUse",
        "--user-id", "alice", "--agent-id", "claude-code", "--repo-id", "svc", "--repo-root", str(repo),
        "--payload", json.dumps({
            "session_id": "sess-1",
            "tool_name": "Bash",
            "tool_input": {"command": "uv run pytest tests/test_db.py"},
            "tool_response": {"exit_code": 0, "stdout": "3 passed"},
        }),
    ])
    assert rc3 == 0

    # Independent MCPServer with matching agent_id="claude-code" immediately sees the learned rule!
    eng = UnifiedMemoryEngine(db_file, profile="coding")
    try:
        server = MCPServer(eng, user_id="alice", agent_id="claude-code", repo_id="svc", repo_root=repo, profile="coding")
        resp = server.handle_message({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_ambient_context",
                "arguments": {"query": "database is locked", "active_files": ["src/db.py"]},
            },
        })
        out = json.loads(resp["result"]["content"][0]["text"])
        assert out["llm_calls"] == 0
        assert "busy_timeout=5000" in out["dynamic_memory"]

        # Persistent G4 WriteCostLimiter survives process restarts and blocks duplicate signals
        dup = eng.ingest_event(
            AgentEvent(event_type="user_message", text="不要用裸 pytest，统一用 uv run pytest"),
            user_id="alice",
            agent_id="claude-code",
            repo_id="svc",
            profile="coding",
        )
        assert dup["written"] is True
    finally:
        eng.close()

    # Fresh engine instance on same DB MUST still suppress identical correction signal!
    eng2 = UnifiedMemoryEngine(db_file, profile="coding")
    try:
        dup2 = eng2.ingest_event(
            AgentEvent(event_type="user_message", text="不要用裸 pytest，统一用 uv run pytest"),
            user_id="alice",
            agent_id="claude-code",
            repo_id="svc",
            profile="coding",
        )
        assert dup2["written"] is False
        assert dup2["reason"] == "duplicate_signal"
    finally:
        eng2.close()


def test_v2_host_agent_id_alignment_isolate_flag_and_cross_agent_sharing_consent(tmp_path):
    """MCP & Hooks align agent_id; --isolate-host splits DB; first cross-agent access prompts before sharing."""
    repo = tmp_path / "monorepo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "auth.py").write_text("def verify(): pass\n", encoding="utf-8")

    # 1. Install Claude Code (shared default) -> MCP and Hooks both pass --agent-id claude-code
    cc_inst = install_host("cc", repo, user_id="maya", profile="coding")
    mcp_args = cc_inst["mcp_config"]["mcpServers"]["agentmem"]["args"]
    assert "--agent-id" in mcp_args and mcp_args[mcp_args.index("--agent-id") + 1] == "claude-code"
    hook_cmd = cc_inst["hooks_config"]["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert '--agent-id "claude-code"' in hook_cmd

    shared_db = repo / ".agentmem" / "memory.db"
    assert shared_db.is_file()

    # 2. Claude Code writes a repo rule tagged agent_id="claude-code"
    eng = UnifiedMemoryEngine(shared_db, profile="coding")
    try:
        w = eng.ingest_rule(
            "/auth/jwt.md",
            title="JWT Algorithm",
            trigger_condition="Verifying JWT in src/auth.py",
            action="Always pin algorithms=['RS256'] in src/auth.py",
            verification_result="Passed auth suite",
            user_id="maya",
            agent_id="claude-code",
            repo_id="monorepo",
            anchors=[CodeAnchor(file_path="src/auth.py")],
            repo_root=repo,
        )
        assert w["accepted"] is True
    finally:
        eng.close()

    # 3. Codex installs on same shared repo -> detects existing claude-code memories & asks for confirmation!
    codex_inst = install_host("codex", repo, user_id="maya", profile="coding")
    assert '--agent-id", "codex"' in codex_inst["config_toml"]
    assert codex_inst["cross_agent_sharing"]["needs_confirmation"] is True
    assert "claude-code" in codex_inst["cross_agent_sharing"]["existing_agents"]

    # 4. Before user confirms, Codex writing/querying sees sharing prompt and does NOT silently mix
    eng = UnifiedMemoryEngine(shared_db, profile="coding")
    try:
        first_write = eng.ingest_turn(
            "Codex checked auth tests.",
            user_id="maya",
            agent_id="codex",
            repo_id="monorepo",
        )
        assert first_write["cross_agent_sharing"]["needs_confirmation"] is True
        pre_amb = eng.ambient_context(
            "JWT algorithms",
            active_files=["src/auth.py"],
            user_id="maya",
            agent_id="codex",
            repo_id="monorepo",
            profile="coding",
        )
        assert pre_amb["cross_agent_sharing"]["needs_confirmation"] is True
        assert "RS256" not in pre_amb["dynamic_memory"]

        # 5. User approves sharing -> Codex immediately reads claude-code's rule (with original agent_id intact!)
        approved = eng.set_agent_sharing("share", user_id="maya", agent_id="codex", repo_id="monorepo")
        assert approved["mode"] == "share"
        assert approved["needs_confirmation"] is False
        post_amb = eng.ambient_context(
            "JWT algorithms",
            active_files=["src/auth.py"],
            user_id="maya",
            agent_id="codex",
            repo_id="monorepo",
            profile="coding",
        )
        assert "cross_agent_sharing" not in post_amb
        assert "RS256" in post_amb["dynamic_memory"]
        assert any(item.get("agent_id") == "claude-code" for item in post_amb["items"])

        # 6. OpenCode chooses isolate -> remains strictly separated
        iso = eng.set_agent_sharing("isolate", user_id="maya", agent_id="opencode", repo_id="monorepo")
        assert iso["mode"] == "isolate"
        oc_amb = eng.ambient_context(
            "JWT algorithms",
            active_files=["src/auth.py"],
            user_id="maya",
            agent_id="opencode",
            repo_id="monorepo",
            profile="coding",
        )
        assert "RS256" not in oc_amb["dynamic_memory"]
    finally:
        eng.close()

    # 7. --isolate-host physically splits DB by agent_id
    iso_inst = install_host("opencode", repo, user_id="maya", profile="coding", isolate_host=True)
    assert iso_inst["isolate_host"] is True
    assert iso_inst["db_path"].endswith("memory.opencode.db")


def test_v3_cross_tenant_forget_blocked_and_derived_rules_cascaded(tmp_path):
    """Tenant B cannot wipe Tenant A's FTS/vector/identifier indexes; Tenant A forget() cascades derived beliefs."""
    eng = UnifiedMemoryEngine(tmp_path / "tenant.db")
    try:
        r_a = eng.ingest_turn(
            "Alice secret project codename is `aurora_v9` running `pyjwt==2.8.0`.",
            user_id="alice",
            agent_id="default",
            session_id="s1",
            timestamp=1_700_000_000.0,
        )
        tid = r_a["turn_id"]
        turn_ref = f"turn:{tid}"

        # Derived belief pointing to Alice's turn
        eng.store.insert_rule(
            user_id="alice",
            agent_id="default",
            session_id="s1",
            kind="belief",
            memory_type="fact",
            epistemic_scope="opinion",
            plain="Alice works on aurora_v9 project.",
            source_turn_ids=[tid],
            timestamp=1_700_000_010.0,
        )

        # Attack: Bob tries to hard-forget Alice's turn:1
        assert eng.forget(turn_ref, hard=True, user_id="bob", agent_id="default") is False

        # Alice's FTS, vectors, exact identifiers, and derived belief MUST remain 100% intact!
        hit = eng.recall("aurora_v9", user_id="alice")
        assert hit["ranked"] and "aurora_v9" in hit["ranked"][0]["plain"]
        assert eng.store.search_raw_turns_fts("aurora_v9", user_id="alice")
        assert eng.store.conn.execute("SELECT count(*) FROM memory_vectors WHERE doc_id=?", (turn_ref,)).fetchone()[0] == 1
        assert eng.store.conn.execute("SELECT count(*) FROM exact_identifiers WHERE memory_id=?", (turn_ref,)).fetchone()[0] >= 1

        # Legitimate forget by Alice deletes turn AND cascades to derived belief!
        assert eng.forget(turn_ref, hard=True, user_id="alice", agent_id="default") is True
        after = eng.recall("aurora_v9", user_id="alice")
        assert after["empty_recall"] is True
        assert eng.store.conn.execute("SELECT count(*) FROM memory_rules WHERE user_id='alice'").fetchone()[0] == 0
    finally:
        eng.close()


def test_v4_multi_process_vector_cache_invalidation_via_data_version(tmp_path):
    """Long-lived engine detects external writes via PRAGMA data_version and refreshes vector cache."""
    db_file = tmp_path / "mp_vec.db"
    reader = UnifiedMemoryEngine(db_file)
    writer = UnifiedMemoryEngine(db_file)
    try:
        writer.ingest_turn("Initial note about quantum_flux_alpha.", user_id="u1", session_id="s1", timestamp=100.0)
        # Warm reader's vector cache (_vec_loaded populated)
        res1 = reader.recall("quantum_flux_alpha", user_id="u1")
        assert res1["ranked"]

        # External connection writes a brand-new turn
        writer.ingest_turn("Follow-up note about nebula_photon_omega.", user_id="u1", session_id="s2", timestamp=200.0)

        # Reader MUST see new vector immediately without restart!
        q_vec = reader.store.embedder.encode(["nebula_photon_omega"])[0]
        vec_hits = reader.store.search_vectors_by_type(
            q_vec,
            doc_type="turn",
            user_id="u1",
            model_name=reader.store.embedder.model_name,
            top_n=5,
        )
        assert vec_hits, "External process vector write was missed due to stale _vec_loaded cache!"
        res2 = reader.recall("nebula_photon_omega", user_id="u1")
        assert res2["ranked"] and "nebula_photon_omega" in res2["ranked"][0]["plain"]
    finally:
        reader.close()
        writer.close()


def test_v5_mcp_content_length_utf8_multibyte_chinese_framing(tmp_path):
    """MCP Content-Length framing must count exact UTF-8 bytes so back-to-back Chinese messages never truncate or hang."""
    eng = UnifiedMemoryEngine(tmp_path / "mcp_zh.db", profile="coding")
    try:
        server = MCPServer(eng, user_id="dev", agent_id="claude-code", repo_id="app", profile="coding")
        msgs = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "memory_retain",
                    "arguments": {"text": "不要使用裸 pytest，统一使用 uv run pytest 执行中文测试套件！"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {"query": "中文测试套件"},
                },
            },
        ]
        # 1. Binary stream (real stdio.buffer path)
        raw_in = b"".join(
            f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
            for body in (json.dumps(m, ensure_ascii=False).encode("utf-8") for m in msgs)
        )
        bin_out = io.BytesIO()
        assert server.serve_stdio(stdin=io.BytesIO(raw_in), stdout=bin_out) == 0
        payload = bin_out.getvalue()
        parsed_bin: list[dict] = []
        cursor = 0
        while cursor < len(payload):
            hdr_end = payload.index(b"\r\n\r\n", cursor)
            cl = int(payload[cursor:hdr_end].decode("ascii").split(":", 1)[1].strip())
            body_start = hdr_end + 4
            parsed_bin.append(json.loads(payload[body_start : body_start + cl].decode("utf-8")))
            cursor = body_start + cl
        assert len(parsed_bin) == 2
        assert parsed_bin[0]["id"] == 1 and parsed_bin[1]["id"] == 2
        search_out = json.loads(parsed_bin[1]["result"]["content"][0]["text"])
        assert search_out["count"] >= 1

        # 2. TextIO stream (StringIO with UTF-8 byte Content-Length)
        text_in = "".join(
            f"Content-Length: {len(s.encode('utf-8'))}\r\n\r\n{s}"
            for s in (json.dumps(m, ensure_ascii=False) for m in msgs)
        )
        text_out = io.StringIO()
        assert server.serve_stdio(stdin=io.StringIO(text_in), stdout=text_out) == 0
        assert '"id": 2' in text_out.getvalue()
    finally:
        eng.close()


def test_v6_path_traversal_blocked_and_default_secret_redaction(tmp_path):
    """C1 rejects '..' and symlink escapes outside repo_root; Raw-First redacts high-confidence secrets by default."""
    outside = tmp_path / "secret.env"
    outside.write_text("OPENAI_API_KEY=sk-proj-supersecretvalue1234567890\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")

    # 1. Parent traversal rejected
    with pytest.raises(ValueError, match="traversal"):
        capture_anchor(repo, file_path="../secret.env")

    # 2. Symlink escape outside repo_root rejected
    escape_link = repo / "leak.env"
    os.symlink(outside, escape_link)
    with pytest.raises(ValueError, match="escapes"):
        capture_anchor(repo, file_path="leak.env")

    # 3. High-confidence secret redaction preserves normal emails/versions/identifiers
    sample = (
        "Contact alice@example.com; deploy pyjwt==2.8.0 via verify_jwt_v2 with "
        "OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmnop and ghp_abcdefghijklmnopqrstuvwxyz123456"
    )
    cleaned, kinds = redact_secrets(sample)
    assert "sk-proj-" not in cleaned
    assert "ghp_" not in cleaned
    assert REDACTED_TOKEN in cleaned
    assert "alice@example.com" in cleaned
    assert "pyjwt==2.8.0" in cleaned
    assert "verify_jwt_v2" in cleaned
    assert "openai_api_key" in kinds and "github_token" in kinds

    eng = UnifiedMemoryEngine(tmp_path / "redact.db")
    try:
        r1 = eng.ingest_turn(sample, user_id="u1", session_id="s1")
        assert r1["secrets_redacted"]
        stored = eng.store.raw_turns_by_ids([r1["turn_id"]], user_id="u1")[0]["text"]
        assert "sk-proj-" not in stored and "pyjwt==2.8.0" in stored

        # Opt-out flag preserves verbatim text when explicitly requested
        fake_tok = "sk-" + "proj-" + "9999999999" + "abcdefghijklmnop"
        r2 = eng.ingest_turn(f"Token {fake_tok}", user_id="u1", session_id="s2", redact_secrets=False)
        stored2 = eng.store.raw_turns_by_ids([r2["turn_id"]], user_id="u1")[0]["text"]
        assert fake_tok in stored2
    finally:
        eng.close()


def test_v7_real_llm_reader_preserves_final_answer(tmp_path):
    """Non-Mock LLM Reader must preserve data['final_answer'] when claims are verified."""

    class StubLiveLLM:
        def complete(self, prompt: str) -> str:
            return json.dumps({
                "final_answer": "Austin, Texas (moved there in 2024).",
                "claims": [{"text": "I moved to Austin", "evidence_ids": ["fact:turn:1"]}],
            })

    eng = UnifiedMemoryEngine(tmp_path / "live_llm.db", llm=StubLiveLLM())
    try:
        eng.ingest_turn("I moved to Austin and currently live there in 2024.", user_id="u1", session_id="s1", timestamp=1_700_000_000.0)
        ans = eng.answer("Where do I live?", user_id="u1", reference_time=1_700_100_000.0)
        assert ans["response"] == "Austin, Texas (moved there in 2024)."
        assert ans["llm_calls"] == 1
    finally:
        eng.close()


def test_v8_non_destructive_cc_hook_merge_chinese_slugs_scope_routing_and_unified_cli(tmp_path, capsys):
    """install_host preserves user hooks; Chinese corrections don't collide; scope routing & CLI unified."""
    repo = tmp_path / "app"
    (repo / ".claude").mkdir(parents=True)
    custom_hook = {"hooks": [{"type": "command", "command": "echo my-custom-hook"}]}
    (repo / ".claude" / "settings.local.json").write_text(
        json.dumps({"hooks": {"UserPromptSubmit": [custom_hook]}}),
        encoding="utf-8",
    )

    install_host("cc", repo, user_id="dev", profile="coding")
    install_host("cc", repo, user_id="dev", profile="coding")  # idempotent reinstall
    saved = json.loads((repo / ".claude" / "settings.local.json").read_text(encoding="utf-8"))
    ups_hooks = saved["hooks"]["UserPromptSubmit"]
    assert len(ups_hooks) == 2
    assert any("my-custom-hook" in json.dumps(h) for h in ups_hooks)
    assert sum(1 for h in ups_hooks if "agentmem-core" in json.dumps(h)) == 1

    # Distinct pure-Chinese corrections must NOT collide on /corrections/signal.md and route to proper scopes
    eng = UnifiedMemoryEngine(tmp_path / "zh_corr.db", profile="coding")
    try:
        r_repo = handle_host_hook(
            "cc",
            "UserPromptSubmit",
            {"session_id": "s1", "prompt": "不要修改 src/db.py 里的连接池，测试统一用 uv run pytest"},
            eng,
            user_id="dev",
            repo_id="app",
            repo_root=repo,
        )
        r_user = handle_host_hook(
            "cc",
            "UserPromptSubmit",
            {"session_id": "s1", "prompt": "以后都用简洁中文列表回复我"},
            eng,
            user_id="dev",
            repo_id="app",
            repo_root=repo,
        )
        assert r_repo["meta"]["correction_captured"] is True
        assert r_user["meta"]["correction_captured"] is True
        assert r_repo["meta"]["correction_scope"] == "repo:app"
        assert r_user["meta"]["correction_scope"] == "user:dev"

        rules = eng.ledger.list_path_facts(user_id="dev", agent_id="claude-code", path_prefix="/corrections")
        assert len(rules) == 2
        assert len({r["vfs_path"] for r in rules}) == 2
    finally:
        eng.close()

    # Unified CLI retain writes into 6+1 raw_turns and is immediately visible to ambient & UnifiedMemoryEngine!
    cli_db = tmp_path / "cli_unified.db"
    assert cli_main(["--db-url", str(cli_db), "retain", "The Atlas worker uses `worker_pool_v3`."]) == 0
    _ = capsys.readouterr()
    assert cli_main(["--db-url", str(cli_db), "ambient", "worker_pool_v3"]) == 0
    amb_cli = json.loads(capsys.readouterr().out)
    assert "worker_pool_v3" in amb_cli["dynamic_memory"]
    assert cli_main(["--db-url", str(cli_db), "health"]) == 0
    h = json.loads(capsys.readouterr().out)
    assert h["schema"] == "raw-first-6+1-tables"
