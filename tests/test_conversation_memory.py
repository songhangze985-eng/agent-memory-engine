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
