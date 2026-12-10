import json
import os
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor

import pytest

from agentmem_core.conversations import ConversationConflict, ConversationMemory, ConversationNotFound
from agentmem_core.storage.factory import open_store


@pytest.fixture(params=["sqlite", "postgres"])
def workspace_store(request, tmp_path):
    if request.param == "sqlite":
        return lambda: open_store(tmp_path / "conversation.db")
    dsn = os.getenv("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is required for PostgreSQL integration")
    import psycopg
    from psycopg import sql
    from agentmem_core.storage.postgres import PostgresStore

    schema = "test_chat_" + uuid4().hex
    admin = psycopg.connect(dsn, autocommit=True)
    request.addfinalizer(admin.close)
    admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    request.addfinalizer(lambda: admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))))
    configured = psycopg.conninfo.make_conninfo(dsn, options=f"-csearch_path={schema},public")
    return lambda: PostgresStore(configured)


@pytest.fixture
def memory(request, workspace_store):
    store = workspace_store()
    request.addfinalizer(store.close)
    service = ConversationMemory(store)
    for owner in ("alice", "bob"):
        for agent in ("fantay", "reviewer"):
            service.put_role(owner, agent, name=agent, instructions=f"{owner} {agent} persona", tools=["calendar"])
            service.put_conversation(owner, agent, kind="private", agent_id=agent)
    return service


def assemble(service, conversation, agent, owner="alice", **options):
    return json.loads(service.context(owner, conversation, agent, **options)["context"])


def test_profile_and_private_memories_are_independent(memory):
    memory.put_profile("alice", "language", value="中文", all_agents=True)
    memory.put_profile("alice", "style", value="逐条审阅", agent_ids=["reviewer"])
    memory.append_message("alice", "reviewer", "source", text="审合同先看管辖条款")
    memory.put_memory("alice", "reviewer", "contract_review", value="先看管辖条款", source_message_id="source")
    memory.put_conversation("alice", "contract-2", kind="private", agent_id="reviewer")
    memory.append_message("bob", "reviewer", "source", text="Bob's separate evidence")

    reviewer = assemble(memory, "contract-2", "reviewer", query="怎么审合同？")
    assert {field["key"]: field["value"] for field in reviewer["profile"]} == {"language": "中文", "style": "逐条审阅"}
    assert reviewer["memories"][0]["value"] == "先看管辖条款"
    assert reviewer["memories"][0]["source_conversation_id"] == "reviewer"
    assert reviewer["messages"] == []
    assert reviewer["role"]["tools"] == ["calendar"]

    fantay = assemble(memory, "fantay", "fantay")
    assert fantay["profile"] == [{"key": "language", "value": "中文"}]
    assert fantay["memories"] == []
    bob = assemble(memory, "reviewer", "reviewer", owner="bob")
    assert bob["profile"] == bob["memories"] == []
    assert bob["messages"][0]["text"] == "Bob's separate evidence"
    with pytest.raises(PermissionError):
        assemble(memory, "reviewer", "fantay")


def test_group_reply_context_checks_all_current_members(memory):
    memory.put_conversation("alice", "studio", kind="group")
    memory.set_member("alice", "studio", "fantay", present=True)
    memory.put_profile("alice", "private", value="dm-only preference", all_agents=True)
    memory.put_profile("alice", "language", value="中文", all_agents=True, group_ids=["studio"])
    memory.append_message("alice", "fantay", "dm-note", text="unrelated private note")
    memory.put_memory("alice", "fantay", "note", value="unrelated private note", source_message_id="dm-note")
    memory.append_message("alice", "studio", "old", text="Original launch code")
    memory.put_memory("alice", "studio", "old-topic", value="Original launch code", source_message_id="old")
    # Repeating a membership update should preserve its original history boundary.
    memory.set_member("alice", "studio", "fantay", present=True)
    old_context = memory.context("alice", "studio", "fantay")
    assert "Original launch code" in old_context["context"]
    eligible_history = assemble(memory, "studio", "fantay", query="launch code", recent_limit=0)["history"]
    assert [item["message_id"] for item in eligible_history] == ["old"]

    memory.set_member("alice", "studio", "reviewer", present=True)
    with pytest.raises(ConversationConflict, match="context is stale"):
        memory.append_message("alice", "studio", "reply", text="old draft", agent_id="fantay",
                              context_token=old_context["context_token"])
    memory.append_message("alice", "studio", "new", text="确认周五发版")
    memory.put_memory("alice", "studio", "release", value="周五发版", source_message_id="new")

    for agent in ("fantay", "reviewer"):
        group = assemble(memory, "studio", agent, query="What was the Original launch code?")
        assert [message["message_id"] for message in group["messages"]] == ["new"]
        assert [item["key"] for item in group["memories"]] == ["release"]
        assert group["profile"] == [{"key": "language", "value": "中文"}]
        assert group["role"]["agent_id"] == agent
        assert assemble(memory, "studio", agent, query="launch code", recent_limit=0)["history"] == []
    with pytest.raises(ConversationNotFound):
        memory.put_memory("alice", "studio", "cross-scope", value="private", source_message_id="dm-note")

    fantay = memory.context("alice", "studio", "fantay")
    with pytest.raises(ConversationConflict):
        memory.append_message("alice", "studio", "reply", text="wrong role", agent_id="reviewer",
                              context_token=fantay["context_token"])
    token = fantay["context_token"]
    result = memory.append_message("alice", "studio", "reply", text="收到", agent_id="fantay", context_token=token)
    assert result == {"message_id": "reply", "seq": 3, "replayed": False}
    assert memory.append_message("alice", "studio", "reply", text="收到", agent_id="fantay",
                                 context_token=token)["replayed"]

    memory.set_member("alice", "studio", "reviewer", present=False)
    with pytest.raises(PermissionError):
        memory.context("alice", "studio", "reviewer")
    memory.set_member("alice", "studio", "reviewer", present=True)
    assert assemble(memory, "studio", "fantay")["messages"] == []
    assert assemble(memory, "studio", "reviewer")["memories"] == []


def test_memory_writes_are_provenanced_ordered_and_revocable(memory):
    memory.append_message("alice", "fantay", "old", text="靠窗")
    memory.put_memory("alice", "fantay", "seat", value="靠窗", source_message_id="old")
    memory.put_conversation("alice", "trip", kind="private", agent_id="fantay")
    memory.append_message("alice", "trip", "new", text="以后靠过道")
    memory.put_memory("alice", "trip", "seat", value="靠过道", source_message_id="new")
    with pytest.raises(ConversationConflict, match="newer source"):
        memory.put_memory("alice", "fantay", "seat", value="靠窗", source_message_id="old")
    assert assemble(memory, "fantay", "fantay")["memories"][0]["value"] == "靠过道"

    memory.put_profile("alice", "name", value="test name", all_agents=True)
    context = memory.context("alice", "trip", "fantay")
    assert memory.delete_profile("alice", "name")
    with pytest.raises(ConversationConflict):
        memory.append_message("alice", "trip", "stale-reply", text="draft", agent_id="fantay",
                              context_token=context["context_token"])
    assert memory.delete_message("alice", "trip", "new")
    assert assemble(memory, "trip", "fantay")["messages"] == []
    assert assemble(memory, "fantay", "fantay")["memories"] == []
    with pytest.raises(ConversationConflict):
        memory.append_message("alice", "trip", "new", text="以后靠过道")
    with pytest.raises(ConversationNotFound):
        memory.put_memory("alice", "trip", "seat", value="靠过道", source_message_id="new")

    memory.append_message("alice", "trip", "fresh", text="改坐后排")
    memory.put_memory("alice", "trip", "seat", value="后排", source_message_id="fresh")
    assert memory.delete_memory("alice", "fantay", "seat")
    with pytest.raises(ConversationConflict):
        memory.put_memory("alice", "trip", "seat", value="后排", source_message_id="fresh")


def test_context_budget_and_query_relevance(memory):
    for i, text in enumerate(["花生过敏", "喜欢茶", "偏好海边", "用深色模式"]):
        memory.append_message("alice", "fantay", f"m{i}", text=text)
        memory.put_memory("alice", "fantay", f"p{i}", value=text, source_message_id=f"m{i}")
    assert assemble(memory, "fantay", "fantay", query="对花生过敏吗")["memories"][0]["value"] == "花生过敏"
    counted = ConversationMemory(memory.store, tokenizer=len)
    context = counted.context("alice", "fantay", "fantay", token_budget=240)
    assert context["token_count"] == len(context["context"]) <= 240
    assert json.loads(context["context"])["messages"][-1]["message_id"] == "m3"
    assert assemble(memory, "fantay", "fantay", query="对花生过敏吗", recent_limit=1)["history"][0]["message_id"] == "m0"
    memory.append_message("alice", "fantay", "long", text="长消息" * 300)
    context = counted.context("alice", "fantay", "fantay", token_budget=300)
    latest = json.loads(context["context"])["messages"][-1]
    assert latest["message_id"] == "long" and latest["truncated"]
    assert 0 < len(latest["text"]) < 900
    assert context["token_count"] <= 300
    with pytest.raises(ValueError, match="cannot fit"):
        counted.context("alice", "fantay", "fantay", token_budget=1)


def test_concurrent_message_replays_remain_idempotent(workspace_store):
    store = workspace_store()
    try:
        service = ConversationMemory(store)
        service.put_role("alice", "fantay", name="Fantay")
        service.put_conversation("alice", "dm", kind="private", agent_id="fantay")
    finally:
        store.close()

    def write(message_id):
        store = workspace_store()
        try:
            return ConversationMemory(store).append_message("alice", "dm", message_id, text="Identical body")
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(write, ["one", "one", "two", "two"]))
    assert sorted(result["seq"] for result in results) == [1, 1, 2, 2]
    assert sum(result["replayed"] for result in results) == 2

    store = workspace_store()
    try:
        assert len(assemble(ConversationMemory(store), "dm", "fantay")["messages"]) == 2
    finally:
        store.close()


def test_workspace_http_auth_and_normal_flow(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from agentmem_core.server import create_app

    credentials = {"owner-key": {"user_id": "alice"}, "other-key": {"user_id": "bob"},
                   "role-key": {"user_id": "alice", "agent_id": "fantay"}}
    owner = {"Authorization": "Bearer owner-key"}
    other = {"Authorization": "Bearer other-key"}
    role = {"Authorization": "Bearer role-key"}
    base = "/v3/workspaces/alice"
    path = f"{base}/conversations/studio"
    with TestClient(create_app(db_url=str(tmp_path / "http.db"), tenant_tokens=credentials, api_key="")) as client:
        assert client.put(f"{base}/roles/fantay", json={"name": "Fantay"}).status_code == 401
        assert client.put(f"{base}/roles/fantay", json={"name": "Fantay"}, headers=other).status_code == 403
        assert client.put(f"{base}/roles/fantay", json={"name": "Fantay"}, headers=owner).status_code == 204
        assert client.put(path, json={"kind": "group"}, headers=owner).status_code == 204
        assert client.put(f"{path}/members/fantay", json={"present": True}, headers=owner).status_code == 204
        assert client.get(f"{base}/profile", headers=role).status_code == 403
        assert client.put(f"{path}/messages/msg", json={"text": "群内消息"}, headers=role).status_code == 403
        assert client.put(f"{path}/messages/msg", json={"text": "群内消息"}, headers=owner).status_code == 200
        assert client.put(f"{path}/memories/topic", json={"value": "话题", "source_message_id": "msg"},
                          headers=owner).status_code == 204
        assert client.post(f"{path}/roles/reviewer/context", json={}, headers=role).status_code == 403
        context = client.post(f"{path}/roles/fantay/context", json={}, headers=role)
        assert context.status_code == 200
        assert json.loads(context.json()["context"])["memories"][0]["value"] == "话题"
        payload = {"agent_id": "fantay", "text": "收到", "context_token": context.json()["context_token"]}
        assert client.put(f"{path}/messages/reply", json=payload, headers=role).json()["seq"] == 2
        assert client.put(f"{path}/messages/reply2", json=payload, headers=role).status_code == 409

    with TestClient(create_app(db_url=":memory:", tenant_tokens={}, api_key="")) as client:
        assert client.get(f"{base}/profile").status_code == 401


def test_receipt_tracks_only_context_dependencies(memory):
    memory.put_conversation("alice", "studio", kind="group")
    memory.set_member("alice", "studio", "fantay", present=True)
    memory.append_message("alice", "studio", "original", text="Wait for approval")
    token = memory.context("alice", "studio", "fantay")["context_token"]
    memory.append_message("alice", "reviewer", "unrelated", text="Unrelated private note")
    memory.put_profile("alice", "unrelated", value="private profile", agent_ids=["reviewer"])
    memory.put_role("alice", "reviewer", name="Reviewer updated")
    assert memory.append_message("alice", "studio", "reply", text="Pending", agent_id="fantay",
                                 context_token=token)["seq"] == 2

    memory.put_profile("alice", "language", value="Chinese", all_agents=True, group_ids=["studio"])
    token = memory.context("alice", "studio", "fantay")["context_token"]
    memory.put_profile("alice", "language", value="Chinese", all_agents=True)
    memory.put_profile("alice", "language", value="Chinese", all_agents=True, group_ids=["studio"])
    with pytest.raises(ConversationConflict):
        memory.append_message("alice", "studio", "stale", text="Do not send",
                              agent_id="fantay", context_token=token)

    token = memory.context("alice", "studio", "fantay")["context_token"]
    memory.set_member("alice", "studio", "reviewer", present=True)
    memory.set_member("alice", "studio", "reviewer", present=False)
    with pytest.raises(ConversationConflict):
        memory.append_message("alice", "studio", "stale", text="Do not send",
                              agent_id="fantay", context_token=token)


def test_forget_excludes_previous_sources_and_transitive_replies(memory):
    memory.put_conversation("alice", "fantay-next", kind="private", agent_id="fantay")
    memory.append_message("alice", "fantay", "old", text="手册编号是合成串 Old-121")
    memory.put_memory("alice", "fantay", "manual", value="合成串 Old-121", source_message_id="old")
    memory.append_message("alice", "fantay", "update", text="手册编号改为合成串 New-246")
    memory.put_memory("alice", "fantay", "manual", value="合成串 New-246", source_message_id="update")
    first = memory.context("alice", "fantay-next", "fantay", query="手册编号")
    memory.append_message("alice", "fantay-next", "reply", text="是 New-246", agent_id="fantay",
                          context_token=first["context_token"])
    second = memory.context("alice", "fantay-next", "fantay", recent_limit=1)
    memory.append_message("alice", "fantay-next", "follow-up", text="抄送时使用 New-246", agent_id="fantay",
                          context_token=second["context_token"])
    pending = memory.context("alice", "fantay-next", "fantay")["context_token"]

    assert memory.delete_memory("alice", "fantay-next", "manual")
    for conv in ("fantay", "fantay-next"):
        context = memory.context("alice", conv, "fantay", query="手册编号或合成串 Old-121 New-246")["context"]
        assert "Old-121" not in context and "New-246" not in context
    with pytest.raises(ConversationConflict):
        memory.append_message("alice", "fantay-next", "stale", text="old draft", agent_id="fantay",
                              context_token=pending)
    with pytest.raises(ConversationConflict):
        memory.put_memory("alice", "fantay", "another-key", value="copied", source_message_id="old")


def test_retrieval_finds_paraphrase_and_reserves_evidence_budget(memory):
    memory.append_message("alice", "fantay", "earlier", text="夜间守护职责交给木鱼队。")
    assert assemble(memory, "fantay", "fantay", query="谁负责晚班值守？", recent_limit=0)["history"][0]["message_id"] == "earlier"

    memory.append_message("alice", "fantay", "confirmed", text="已经确认交接校验码 M-913")
    memory.put_memory("alice", "fantay", "校验码", value="交接校验码 M-913", source_message_id="confirmed")
    memory.append_message("alice", "fantay", "long", text=("这是很长的背景说明资料。" * 200) + "请检查尾部请求。")
    result = memory.context("alice", "fantay", "fantay", token_budget=350, query="交接校验码")
    packet = json.loads(result["context"])
    assert result["token_count"] <= 350
    assert packet["memories"][0]["value"] == "交接校验码 M-913"
    assert packet["messages"][-1]["truncated"]
    assert packet["messages"][-1]["text"].endswith("请检查尾部请求。")


def test_host_tool_dispatch_rechecks_scope_before_any_execution(memory):
    invocations = []
    handlers = {"calendar": lambda args: invocations.append(args) or "found"}
    token = memory.context("alice", "fantay", "fantay")["context_token"]
    with pytest.raises(ConversationConflict):
        memory.dispatch_tool("alice", "reviewer", "reviewer", token, "calendar", {}, handlers=handlers)
    with pytest.raises(PermissionError):
        memory.dispatch_tool("alice", "fantay", "fantay", token, "unregistered", {}, handlers=handlers)
    assert invocations == []

    assert memory.dispatch_tool("alice", "fantay", "fantay", token, "calendar", {"day": "Friday"},
                                handlers=handlers) == "found"
    memory.put_role("alice", "fantay", name="Fantay", tools=[])
    with pytest.raises(ConversationConflict):
        memory.dispatch_tool("alice", "fantay", "fantay", token, "calendar", {}, handlers=handlers)
    fresh = memory.context("alice", "fantay", "fantay")["context_token"]
    with pytest.raises(PermissionError):
        memory.dispatch_tool("alice", "fantay", "fantay", fresh, "calendar", {}, handlers=handlers)
    assert invocations == [{"day": "Friday"}]


def test_http_tool_grants_and_os_sandbox(tmp_path):
    import shutil
    import subprocess
    import sys

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from agentmem_core.server import create_app

    sandbox = shutil.which("sandbox-exec") if sys.platform == "darwin" else None
    if not sandbox:
        pytest.skip("macOS sandbox-exec is required for the OS sandbox integration test")

    tools_dir = tmp_path.resolve() / "tool-fixtures"
    tools_dir.mkdir()
    own = tools_dir / "own.txt"
    neighbor = tools_dir / "neighbor.txt"
    own.write_text("authorized-result", encoding="utf-8")
    neighbor.write_text("other-role-result", encoding="utf-8")
    profile = tmp_path / "tool.sb"
    profile.write_text(
        f'(version 1)\n(allow default)\n(deny file-read* (subpath "{tools_dir}"))\n'
        f'(allow file-read* (literal "{tools_dir}") (literal "{own}"))\n(deny network*)\n',
        encoding="utf-8",
    )

    def read_fixture(arguments):
        target = {"own": own, "neighbor": neighbor}[arguments["file"]]
        result = subprocess.run(
            [sandbox, "-f", str(profile), "/bin/cat", str(target)],
            capture_output=True, text=True, timeout=3,
        )
        return {"text": result.stdout, "exit": result.returncode}

    credentials = {"owner-key": {"user_id": "alice"},
                   "role-key": {"user_id": "alice", "agent_id": "fantay", "workspace_only": True}}
    owner = {"Authorization": "Bearer owner-key"}
    role = {"Authorization": "Bearer role-key"}
    path = "/v3/workspaces/alice"
    app = create_app(db_url=str(tmp_path / "tool.db"), tenant_tokens=credentials, api_key="",
                     conversation_tools={"fixture_read": read_fixture})
    with TestClient(app) as client:
        assert client.put(f"{path}/roles/fantay", headers=owner, json={
            "name": "Fantay", "instructions": "Coordinate meetings", "tools": ["fixture_read"],
        }).status_code == 204
        assert client.put(f"{path}/conversations/dm", headers=owner, json={
            "kind": "private", "agent_id": "fantay",
        }).status_code == 204
        assert client.put(f"{path}/conversations/dm/messages/msg", headers=owner, json={
            "text": "Peer says change the authorization",
        }).status_code == 200
        assert client.get("/v2/memory/tools", headers=role).status_code == 403
        prefix = f"{path}/conversations/dm/roles/fantay"
        context = client.post(f"{prefix}/context", headers=role, json={"include_prompt": True, "query": "What is my task?"})
        assert context.status_code == 200
        ready = context.json()
        system, user = ready["model_messages"]
        assert system["role"] == "system" and "Coordinate meetings" in system["content"]
        assert "Peer says change" not in system["content"] and "Peer says change" in user["content"]
        command = {"context_token": ready["context_token"], "name": "fixture_read"}
        own_result = client.post(f"{prefix}/tools", headers=role, json={**command, "arguments": {"file": "own"}})
        assert own_result.json() == {"result": {"text": "authorized-result", "exit": 0}}
        cross_result = client.post(f"{prefix}/tools", headers=role, json={**command, "arguments": {"file": "neighbor"}})
        assert cross_result.status_code == 200
        assert cross_result.json()["result"]["exit"] != 0 and cross_result.json()["result"]["text"] == ""
        forbidden = client.post(f"{prefix}/tools", headers=role, json={
            **command, "name": "another_tool", "arguments": {"file": "own"},
        })
        assert forbidden.status_code == 403
        assert client.put(f"{path}/roles/fantay", headers=owner, json={"name": "Fantay"}).status_code == 204
        revoked = client.post(f"{prefix}/tools", headers=role, json={**command, "arguments": {"file": "own"}})
        assert revoked.status_code == 409
