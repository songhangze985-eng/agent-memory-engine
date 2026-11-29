import json
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pytest

from agentmem_core import CognitiveMemoryEngine
from agentmem_core.store import Store
from agentmem_core.temporal import parse_temporal_intent
from agentmem_core.textutil import normalize_entity, tokenize_for_fts
from agentmem_core.vector import HashedTfidfEmbedder


def stamp(date):
    return datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()


def test_version_ledger_preserves_all_three_raw_sources_and_search_indexes():
    engine = CognitiveMemoryEngine()
    first = engine.add("设计评审的预算为5000元。", timestamp=1)
    second = engine.add("[step:8] 设计评审的预算改为8000元。", timestamp=2)
    third = engine.add("设计评审的预算改为3000元。", timestamp=3)
    ids = [entry["operations"][0]["line_id"] for entry in (first, second, third)]
    chain = engine.store.get_fact_chain(ids[0])
    assert [fact["id"] for fact in chain] == ids
    assert [fact["status"] for fact in chain] == ["superseded", "superseded", "active"]
    assert [fact["valid_until"] for fact in chain] == [2, 3, None]
    assert [fact["supersedes_id"] for fact in chain] == [None, *ids[:2]]
    assert ids[1] in {fact["id"] for fact in engine.store.search_vector("8000", include_superseded=True)}
    assert ids[1] in {fact["id"] for fact in engine.store.search_bm25("8000", include_superseded=True)}
    assert len(engine.store.search_entity_inverted(["设计评审"], include_superseded=True)) == 3
    current = engine.retrieve("设计评审现在的预算是多少？", timestamp=4, read_only=True, include_raw_turns=True)
    assert current["ranked"][0]["id"] == ids[-1]
    assert current["drilldown_turns"]
    assert "3000" in engine.render() and "5000" not in engine.render()
    assert not engine.delete(ids[0], user_id="wrong", hard=True)
    assert engine.delete(ids[0], hard=True)
    assert engine.store.conn.execute("SELECT count(*) FROM memory_rules").fetchone()[0] == 0
    assert engine.store.conn.execute("SELECT count(*) FROM memory_fts WHERE doc_type='rule'").fetchone()[0] == 0
    assert engine.store.conn.execute("SELECT count(*) FROM memory_vectors WHERE doc_type='rule'").fetchone()[0] == 0
    assert len(engine.store.get_turn_window([1], window=2)) == 3


def test_raw_logs_are_immediate_lossless_and_windows_cannot_escape_scope():
    engine = CognitiveMemoryEngine()
    ids = {"first": [], "second": []}
    for index in range(5):
        for session in ids:
            raw = f"  {session} message {index}\n"
            ids[session].append(engine.add(raw, timestamp=index, session_id=session, role="assistant", sync=False)["turn_id"])
    denied = engine.add("another tenant", timestamp=1, user_id="different", session_id="first", sync=False)["turn_id"]
    selected = [ids["first"][1], ids["first"][2], ids["second"][-1], denied]
    turns = engine.store.get_turn_window(selected, window=1)
    expected = sorted(ids["first"][:4] + ids["second"][-2:])
    assert [turn["turn_id"] for turn in turns] == expected
    assert turns[0]["text"] == "  first message 0\n" and turns[0]["role"] == "assistant"
    assert not engine.store.snapshot() and len(engine.pending) == 11
    assert engine.store.get_turn_window([denied], window=0, user_id="different")[0]["turn_id"] == denied
    engine.drain(user_id="default")
    source_ids = {source for fact in engine.store.snapshot(scope=("default", "default", None)) for source in fact["source_turn_ids"]}
    assert source_ids == set(ids["first"] + ids["second"])


def test_fts_tokenizer_and_native_bm25_handle_cjk_versions_and_metacharacters():
    engine = CognitiveMemoryEngine()
    allergy = engine.add("老周对苯甲酸钠过敏。", timestamp=1)["operations"][0]["line_id"]
    version = engine.add("Build v2.4.1-rc3 uses module_id under src/app.", timestamp=2)["operations"][0]["line_id"]
    engine.add("Build v2.4.1-rc4 uses another module.", timestamp=3)
    assert tokenize_for_fts("苯甲酸钠") == "苯 甲 酸 钠 苯甲 甲酸 酸钠"
    assert tokenize_for_fts("v2.4.1-rc3 module_id src/app") == "v2.4.1-rc3 module_id src/app"
    assert engine.store.search_bm25('"(苯甲酸钠):"')[0]["id"] == allergy
    results = engine.store.search_bm25(':("v2.4.1-rc3")')
    assert [fact["id"] for fact in results] == [version]
    assert results[0]["bm25_score"] < 0
    assert not engine.store.search_bm25('"(*)::!!!')


def test_one_hop_entity_normalization_is_exact_and_never_uses_tags():
    store = Store()
    with store.transaction():
        ids = [
            store.insert_rule(
                plain=key,
                title=key,
                kind="world",
                memory_type="fact",
                epistemic_scope="world",
                ingest_time=index,
                event_time_start=index,
                zkeys=[key, "类目:共享", "实体:第二跳"] if index == 0 else [key, "类目:共享"],
            )["id"]
            for index, key in enumerate(["人物:老周", "实体:老周", "老周", "实体:第二跳", "实体:他人"])
        ]
    assert normalize_entity(" 人物： 老 周 ") == normalize_entity("实体:老周") == "老周"
    assert normalize_entity("Entity: Interstellar") == "interstellar"
    assert {fact["id"] for fact in store.search_entity_inverted(["老周"])} == set(ids[:3])
    assert store.search_entity_inverted(["类目:共享", "标签：老周", "话题:时事杂讯"]) == []


def test_temporal_lookup_prefers_correct_superseded_year_and_preserves_event_time():
    engine = CognitiveMemoryEngine()
    with engine.store.transaction():
        fact_id = engine.store.insert_rule(
            plain="Alex lived in Rome",
            title="Alex lived in Rome",
            kind="world",
            memory_type="fact",
            epistemic_scope="world",
            ingest_time=stamp("2024-06-01"),
            event_time_start=stamp("2024-06-01"),
            zkeys=["实体:Alex"],
        )["id"]
    for year, place in ((2025, "Paris"), (2026, "Berlin")):
        fact_id = engine.store.supersede_fact(
            fact_id,
            plain=f"Alex住在{place}",
            ingest_time=stamp(f"{year}-06-01"),
            event_time_start=stamp(f"{year}-06-01"),
        )
    now = stamp("2026-11-19")
    intent = parse_temporal_intent("Alex去年住在哪里？", now)
    assert intent.is_historical and (intent.start_ts, intent.end_ts) == (stamp("2025-01-01"), stamp("2026-01-01"))
    assert parse_temporal_intent("before the second revision", now).rev_index == 1
    assert parse_temporal_intent("上周三发生了什么？", now).start_ts == stamp("2026-11-11")
    assert parse_temporal_intent("What happened on 2025-08-19?", now).end_ts == stamp("2025-08-20")
    facts = engine.store.search_temporal(start_ts=intent.start_ts, end_ts=intent.end_ts)
    assert len(facts) == 1 and facts[0]["status"] == "superseded"
    retrieved = engine.retrieve("Alex去年住在哪里？", timestamp=now, read_only=True)
    assert retrieved["ranked"][0]["id"] == facts[0]["id"]
    assert "Paris" in engine.answer("Alex去年住在哪里？", retrieved=retrieved)["response"]
    assert "Berlin" not in engine.answer("Alex去年住在哪里？", retrieved=retrieved)["response"]
    before = engine.retrieve("Alex上次住在哪里？", timestamp=now, read_only=True)
    assert before["ranked"][0]["id"] == facts[0]["id"] and before["ranked"][0]["temporal_match"]
    original = "Yesterday I reviewed that release."
    written = engine.add(original, timestamp=now)
    row = engine.store.get_line(written["operations"][0]["line_id"])
    assert "2026-11-18" in row["plain"] and row["event_time_start"] == stamp("2026-11-18")
    assert engine.store.get_turn_window([written["turn_id"]], window=0)[0]["text"] == original


def test_vector_cache_survives_reopen_and_retrieval_sql_is_bounded(tmp_path):
    class Counting(HashedTfidfEmbedder):
        def __init__(self):
            super().__init__()
            self.calls = []

        def encode(self, texts):
            self.calls.extend(texts)
            return super().encode(texts)

    path = tmp_path / "ledger.db"
    embedder = Counting()
    engine = CognitiveMemoryEngine(path, vector=embedder)
    for index in range(300):
        engine.add(f"Atlas release notes record {index}.", timestamp=index)
    assert engine.store.conn.execute("SELECT count(*) FROM memory_vectors WHERE doc_type='rule'").fetchone()[0] == 300
    vector = engine.store.conn.execute("SELECT dim,vec FROM memory_vectors WHERE doc_type='rule' LIMIT 1").fetchone()
    assert len(vector[1]) == vector[0] * 4 and np.linalg.norm(np.frombuffer(vector[1], dtype="<f4")) == pytest.approx(1)
    engine.store.close()
    reopened = CognitiveMemoryEngine(path, vector=embedder)
    calls_before = len(embedder.calls)
    sql = []
    reopened.store.conn.set_trace_callback(sql.append)
    result = reopened.retrieve("What do Atlas release notes say?", timestamp=301, read_only=True, include_raw_turns=True)
    assert result["ranked"] and result["drilldown_turns"]
    assert len(embedder.calls) - calls_before <= 3
    top_level = [statement for statement in sql if not statement.startswith("--")]
    assert len(top_level) < 35
    assert not any("timeline" in statement for statement in top_level)
    assert not any(statement.lstrip().startswith(("UPDATE", "INSERT", "DELETE")) for statement in top_level)
    assert reopened.store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_dedup_and_rendering_survive_storage():
    engine = CognitiveMemoryEngine()
    for _ in range(8):
        engine.add("团队每周三下午三点开周会。")
    engine.add("老周对花粉过敏。")
    habit, exception = engine.store.snapshot()
    assert len(habit["source_turn_ids"]) == 8
    assert exception["plain"]
    rendered = engine.render()
    assert rendered.count("每周三") == 1 and "\n\n# 健康禁忌" in rendered


def test_legacy_lines_migrate_versions_and_only_verifiable_source_pointers(tmp_path):
    from agentmem_core.migration import migrate_v1_to_raw_first

    legacy_path = tmp_path / "legacy_v1.db"
    target_path = tmp_path / "migrated.db"
    with sqlite3.connect(legacy_path) as db:
        db.executescript("""
        CREATE TABLE raw_turns(
            turn_id INTEGER PRIMARY KEY, user_id TEXT, agent_id TEXT, session_id TEXT,
            role TEXT, text TEXT, event_ts REAL, ingest_ts REAL
        );
        INSERT INTO raw_turns VALUES(1,'default','default','default','user','[step 1] old fact',1,1);
        INSERT INTO raw_turns VALUES(2,'default','default','default','user','[step 2] new fact',2,2);
        CREATE TABLE facts(
            id TEXT PRIMARY KEY, user_id TEXT, agent_id TEXT, session_id TEXT,
            plain TEXT, memory_type TEXT, epistemic_scope TEXT, status TEXT,
            source_turn_ids TEXT, ingest_time REAL, event_time_start REAL
        );
        INSERT INTO facts VALUES('f1','default','default','default','old fact','fact','world','superseded','[1]',1,1);
        INSERT INTO facts VALUES('f2','default','default','default','new fact','fact','world','active','[1,2]',2,2);
        """)
    summary = migrate_v1_to_raw_first(legacy_path, target_path)
    assert summary["turns_migrated"] == 2 and summary["facts_migrated"] == 2
    first = Store(target_path)
    assert first.search_bm25("new fact")[0]["plain"] == "new fact"
    assert first.conn.execute("PRAGMA foreign_key_check").fetchall() == []
    first.close()
    reopened = Store(target_path)
    assert reopened.conn.execute("SELECT count(*) FROM raw_turns").fetchone()[0] == 2
    active = reopened.snapshot(include_superseded=False)
    obs_id = reopened.insert_observation("Current color", derived_from_fact_ids=[active[0]["id"]], source_turn_ids=[2])
    assert reopened.list_observations()[0]["id"] == obs_id
    assert reopened.list_observations(user_id="another") == []
    reopened.close()
