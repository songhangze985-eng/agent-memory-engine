import io
import json

import pytest

from agentmem_core.embeddings import OpenAICompatibleEmbedder
from agentmem_core.engine import CognitiveMemoryEngine
from agentmem_core.lifecycle import line_body
from agentmem_core.router import CASUAL, TASK
from agentmem_core.vector import HashedTfidfEmbedder


def _engine(**kwargs):
    return CognitiveMemoryEngine(vector=HashedTfidfEmbedder(), **kwargs)


def test_mock_write_keeps_three_facts_in_one_sentence():
    engine = _engine()
    result = engine.add("老周对花粉过敏，苏晚的门禁密码是7341，团队每周三下午三点开周会。", timestamp=1)
    assert len(result["facts"]) >= 1 and len(result["operations"]) >= 1
    lines = engine.store.snapshot()
    joined = "\n".join(line["plain"] for line in lines)
    assert "花粉" in joined and "7341" in joined and "周三下午三点" in joined


@pytest.mark.parametrize("original,revocation,query", [
    ("老周对花粉过敏。", "老周不再对花粉过敏。", "老周对什么过敏？"),
    ("团队每周三下午三点开周会。", "取消本周周会。", "什么时候开周会？"),
    ("苏晚的门禁密码是7341。", "请忘掉苏晚的门禁密码。", "苏晚的门禁密码是多少？"),
])
def test_delete_line_soft_then_scoped_hard(original, revocation, query):
    engine = _engine()
    line_id = engine.add(original, timestamp=1, user_id="alice")["operations"][0]["line_id"]
    assert engine.add(revocation, timestamp=2, user_id="alice")["operations"][0]["action"] == "DELETE_LINE"
    assert engine.retrieve(query, user_id="alice", read_only=True)["empty_retrieval"]
    assert not engine.delete(line_id, user_id="bob", hard=True)
    line = engine.store.get_line(line_id, scope=("alice", "default", None), include_deleted=True)
    assert not line["active"] and line["valid_until"] == 2
    audit = engine.store.historical_versions([line_id], scope=("alice", "default", None))
    assert [(fact["revision"], fact["valid_until"]) for fact in audit] == [(0, 2)]
    assert engine.delete(line_id, user_id="alice", hard=True, timestamp=3)
    assert engine.store.conn.execute("SELECT count(*) FROM memory_rules").fetchone()[0] == 0
    assert engine.store.conn.execute("SELECT count(*) FROM memory_fts WHERE doc_type='rule'").fetchone()[0] == 0
    assert engine.store.conn.execute("SELECT count(*) FROM memory_vectors WHERE doc_type='rule'").fetchone()[0] == 0


def test_category_hub_and_noise_never_expand_as_graph_edges():
    engine = _engine()
    with engine.store.transaction():
        for index in range(10):
            text = f"Alice starred in film Title{index}" if index == 0 else f"Viewer saw film Title{index}"
            keys = (["实体:Alice", "实体:Title0", "类目:movie"] if index == 0 else [f"实体:Title{index}", "类目:movie"])
            engine.store.insert_rule(
                plain=text,
                title=text,
                kind="world",
                memory_type="fact",
                epistemic_scope="world",
                ingest_time=1,
                event_time_start=1,
                zkeys=keys,
            )
    assert not engine.store.search_entity_inverted(["类目:影视", "话题:时事杂讯"])
    hashed = engine.search_z_hash(["实体:Alice"])
    assert [hit["plain"] for hit in hashed] == ["Alice starred in film Title0"]
    result = engine.retrieve("Which film did Alice star in?", read_only=True)
    assert result["ranked"][0]["plain"] == "Alice starred in film Title0"
    assert [fact["plain"] for fact in result["ranked"] if fact["entity_anchor"]] == [hashed[0]["plain"]]


def test_category_word_alone_stays_casual_and_does_not_speak_unrelated_facts():
    engine = _engine()
    engine.add("李楠将前往青岛参加供应商会谈。", timestamp=1)
    engine.add("老周对苯甲酸钠过敏，不能食用含该防腐剂的食品。", timestamp=2)
    query = "海边城市适合散步吗"
    result = engine.retrieve(query, timestamp=3)
    assert result["parsed_query"]["categories"] == ["类目:地点"]
    assert result["route"] == CASUAL and result["empty_retrieval"]
    answer = engine.answer(query, timestamp=3, retrieved=result)
    assert answer["response"] == ""
    assert "供应商会谈" not in answer["response"] and "苯甲酸钠" not in answer["response"]
    asked = engine.retrieve("李楠将前往青岛参加什么？", timestamp=4, read_only=True)
    assert asked["route"] == TASK and "供应商会谈" in asked["context"]


def test_origin_hints_do_not_create_entity_anchors_or_sort_by_semantic_distance():
    engine = _engine(enable_casual_bypass=False)
    engine.add("老周对苯甲酸钠过敏，不能食用含该防腐剂的食品。", timestamp=1)
    engine.add("苏晚的门禁密码是7341。", timestamp=2)
    engine.add("仓库备用钥匙放在绿色铁盒。北岛项目的内部代号是青柠。", timestamp=3)
    engine.add("本周周会改到周五上午十点。张敏将前往京都参加设计评审。李楠将前往青岛参加供应商会谈。", timestamp=4)
    for query in ("市面上常见的食品添加剂有哪些", "门锁坏了怎么办"):
        result = engine.retrieve(query, timestamp=5, read_only=True)
        assert result["route"] == TASK and not result["empty_retrieval"]
        assert all(not fact["entity_anchor"] for fact in result["ranked"])
        answer = engine.answer(query, retrieved=result)
        assert "苯甲酸钠" not in answer["response"] and "7341" not in answer["response"]


def test_call_local_clock_and_pending_flush_are_scoped():
    engine = _engine(clock=lambda: 50.0)
    engine.add("苏晚的门禁密码是7341。", user_id="alice", timestamp=10, sync=False)
    engine.add("苏晚的门禁密码是9821。", user_id="bob", timestamp=20, sync=False)
    assert engine.retrieve("苏晚的门禁密码是多少？", user_id="alice", flush_pending=False)["empty_retrieval"]
    result = engine.retrieve("苏晚的门禁密码是多少？", user_id="alice", timestamp=30)
    assert "7341" in result["context"] and "9821" not in result["context"]
    assert [job["scope"][0] for job in engine.pending] == ["bob"]
    engine.answer("苏晚的门禁密码是多少？", user_id="alice", timestamp=40)
    assert engine._now() == 50.0
    with pytest.raises(ValueError, match="different user"):
        engine.answer("苏晚的门禁密码是多少？", user_id="bob", retrieved=result)
    engine.set_time(60)
    assert engine._now() == 60
    engine.reset_clock()
    assert engine._now() == 50


def test_scoped_readers_see_only_the_requested_tenant():
    engine = _engine()
    engine.add("老周对苯甲酸钠过敏。", user_id="alice", timestamp=1)
    retrieved = engine.retrieve("老周对什么过敏？", user_id="alice", read_only=True)
    assert "苯甲酸钠" in retrieved["context"]
    assert engine.render() == ""
    assert engine.has_facts() is False
    assert "苯甲酸钠" in engine.render(user_id="alice")
    assert engine.has_facts(user_id="alice") is True
    assert [hit["plain"].rstrip("。") for hit in engine.search_z_hash(["人物:老周"], user_id="alice")] == ["老周对苯甲酸钠过敏"]
    assert engine.search_z_hash(["人物:老周"]) == []

    engine.add("苏晚的门禁密码是7341。", timestamp=2)
    engine.add("苏晚的门禁密码是9821。", user_id="bob", timestamp=2)
    assert "7341" in engine.render() and "苯甲酸钠" not in engine.render() and "9821" not in engine.render()
    bob = engine.render(user_id="bob")
    assert "9821" in bob and "7341" not in bob and "苯甲酸钠" not in bob
    assert engine.has_facts(user_id="bob") is True
    assert [hit["plain"].rstrip("。") for hit in engine.search_z_hash(["人物:苏晚"])] == ["苏晚的门禁密码是7341"]
    assert [hit["plain"].rstrip("。") for hit in engine.search_z_hash(["人物:苏晚"], user_id="bob")] == ["苏晚的门禁密码是9821"]
    assert engine.search_z_hash(["人物:老周"]) == [] and engine.search_z_hash(["人物:老周"], user_id="bob") == []
    assert "7341" not in engine.render(user_id="alice") and "9821" not in engine.render(user_id="alice")
    assert engine.search_z_hash(["人物:苏晚"], user_id="alice") == []
    assert engine.has_facts(user_id="carol") is False

    engine.add("仓库备用钥匙放在绿色铁盒。", user_id="alice", session_id="s2", timestamp=3)
    alice_all = engine.render(user_id="alice")
    assert "绿色铁盒" in alice_all and "苯甲酸钠" in alice_all
    assert "绿色铁盒" not in engine.render(user_id="alice", session_id="default")
    assert engine.has_facts(user_id="alice", session_id="missing") is False
    assert "绿色铁盒" in engine.search_z_hash(["事件:仓库备用钥匙"], user_id="alice")[0]["plain"]
    assert engine.search_z_hash(["事件:仓库备用钥匙"], user_id="alice", session_id="default") == []
    assert "绿色铁盒" not in engine.render() and "绿色铁盒" not in engine.render(user_id="bob")

    engine.add("李楠将前往青岛参加供应商会谈。", user_id="alice", agent_id="beta", session_id="s2", timestamp=4)
    scoped = {"user_id": "alice", "agent_id": "beta", "session_id": "s2"}
    assert "青岛" not in engine.render(user_id="alice")
    assert engine.has_facts(user_id="alice", agent_id="beta") is True
    assert engine.has_facts(user_id="alice", agent_id="beta", session_id="default") is False
    assert "青岛" in engine.render(**scoped)
    assert engine.has_facts(**scoped) is True
    assert "青岛" in engine.search_z_hash(["人物:李楠"], **scoped)[0]["plain"]
    assert engine.search_z_hash(["人物:李楠"], user_id="alice") == []


def test_sql_statement_count_constant_and_scope_isolation(tmp_path):
    engine = _engine(db_path=tmp_path / "scope.db")
    engine.add("苏晚的门禁密码是7341。", user_id="alice", agent_id="one", session_id="s1", timestamp=1)
    engine.add("苏晚的门禁密码是9821。", user_id="bob", agent_id="one", session_id="s1", timestamp=1)

    def traced_search():
        queries = []
        engine.store.conn.set_trace_callback(queries.append)
        try:
            result = engine.retrieve("苏晚的门禁密码是多少？", user_id="alice", agent_id="one", read_only=True)
        finally:
            engine.store.conn.set_trace_callback(None)
        assert "7341" in result["context"] and "9821" not in result["context"]
        return sum(not query.startswith("--") for query in queries)

    baseline = traced_search()
    with engine.store.transaction():
        scope = ("alice", "one", "s2")
        for index in range(300):
            text = f"record details {index}"
            engine.store.insert_rule(
                plain=text,
                title=text,
                kind="world",
                memory_type="fact",
                epistemic_scope="world",
                user_id=scope[0],
                agent_id=scope[1],
                session_id=scope[2],
                ingest_time=2,
                event_time_start=2,
                zkeys=[f"实体:record{index}"],
            )
    assert traced_search() <= baseline + 5
    assert baseline < 45
    assert engine.store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    for tenant in ({"user_id": "alice", "agent_id": "two"}, {"user_id": "alice", "agent_id": "one", "session_id": "s2"}):
        result = engine.retrieve("苏晚的门禁密码是多少？", **tenant, read_only=True)
        assert "7341" not in result["context"] and "9821" not in result["context"]
    assert "9821" in engine.retrieve("苏晚的门禁密码是多少？", user_id="bob", agent_id="one", read_only=True)["context"]


def test_openai_compatible_vectors_are_cached_by_revision_and_fall_back(monkeypatch):
    calls = []

    def response(request, *, timeout):
        assert request.full_url == "https://example.invalid/v1/embeddings"
        assert request.get_header("Authorization") == "Bearer test-key"
        body = json.loads(request.data)
        assert body["model"] == "demo"
        texts = body["input"]
        calls.append(texts)
        return io.BytesIO(json.dumps({"data": [{"index": index, "embedding": [1, 0] if text != "另一个" else [0, 1]}
                                              for index, text in reversed(list(enumerate(texts)))]}).encode())

    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "demo")
    monkeypatch.setattr("urllib.request.urlopen", response)
    remote = OpenAICompatibleEmbedder.from_env()
    facts = [{"id": "first", "text": "film", "revision": 0}, {"id": "second", "text": "另一个", "revision": 0}]
    assert remote.search("电影", facts)[0]["id"] == "first"
    assert remote.search("电影", facts)[0]["vector_score"] == 1
    assert calls == [["电影"], ["film", "另一个"], ["电影"]]
    facts[0] = {**facts[0], "revision": 1}
    remote.search("电影", facts)
    assert calls[-1] == ["film"]
    remote.forget("first")
    assert all(key[0] != "first" for key in remote._vectors)

    def unavailable(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", unavailable)
    assert remote.search("另一个", facts)[0]["id"] == "second"
