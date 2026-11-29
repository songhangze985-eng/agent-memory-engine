"""Phase 2 tests: real LanceDB ANN sidecar, LRU matrix cache, tiered ONNX embedder + asymmetric queries,
complexity-gated LLM Query Planner, adaptive turn+-1 expansion, generalized supersede & strict attribution.
"""
from __future__ import annotations

import json
import numpy as np
import pytest

from agentmem_core import UnifiedMemoryEngine
from agentmem_core.embeddings import encode_query_vector, is_neural_embedder, resolve_embedder
from eval.attribution.classify import classify_failure, classify_failure_detail, summarize_attribution


def test_real_lancedb_ann_sidecar_upsert_search_and_delete(tmp_path):
    pytest.importorskip("lancedb")
    lance_base = tmp_path / "lance_workspace"
    eng = UnifiedMemoryEngine(f"lancedb:///{lance_base}")
    try:
        r1 = eng.ingest_turn("Deploy service_alpha to Tokyo cluster.", user_id="u1", session_id="s1", timestamp=100.0)
        r2 = eng.ingest_turn("Backup worker_beta writes parquet archives.", user_id="u1", session_id="s2", timestamp=200.0)
        assert r1["turn_id"] and r2["turn_id"]

        # Verify actual LanceDB tables exist on disk (not a dead placeholder!)
        db = eng.store._get_lance_db()
        assert db is not None
        lance_tables = [t for t in eng.store._lance_list_table_names(db) if t.startswith("mem_vecs_")]
        assert lance_tables, "Expected real LanceDB vector table on disk!"

        # Vector search goes directly through LanceDB ANN sidecar
        q_vec = eng.store.embedder.encode(["Tokyo cluster service_alpha"])[0]
        hits = eng.store.search_vectors_by_type(
            q_vec,
            doc_type="turn",
            user_id="u1",
            model_name=eng.store.embedder.model_name,
            top_n=5,
        )
        assert hits and hits[0][0] == f"turn:{r1['turn_id']}"

        # Hard forget removes vector from LanceDB too
        assert eng.forget(f"turn:{r1['turn_id']}", hard=True, user_id="u1") is True
        hits_after = eng.store.search_vectors_by_type(
            q_vec,
            doc_type="turn",
            user_id="u1",
            model_name=eng.store.embedder.model_name,
            top_n=5,
        )
        assert all(h[0] != f"turn:{r1['turn_id']}" for h in hits_after)
    finally:
        eng.close()


def test_asymmetric_query_encoding_and_tiered_embedder():
    class SpyAsymmetricEmbedder:
        model_name = "spy-asym:4"

        def __init__(self):
            self.passage_calls = 0
            self.query_calls = 0

        def encode(self, texts):
            self.passage_calls += len(texts)
            return np.asarray([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

        def encode_queries(self, texts):
            self.query_calls += len(texts)
            return np.asarray([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    spy = SpyAsymmetricEmbedder()
    assert is_neural_embedder(spy) is True
    v = encode_query_vector(spy, "hello")
    assert v.shape == (4,) and spy.query_calls == 1 and spy.passage_calls == 0

    eng = UnifiedMemoryEngine(":memory:", vector=spy)
    try:
        eng.ingest_turn("Spicy ramen notes.", user_id="u1", session_id="s1")
        assert spy.passage_calls == 1
        eng.recall("food recommendation", user_id="u1")
        assert spy.query_calls == 2
    finally:
        eng.close()

    # Default hash fallback works with zero external deps
    default_emb = resolve_embedder(None)
    assert not is_neural_embedder(default_emb)


def test_local_onnx_bge_semantic_preference_retrieval(tmp_path):
    pytest.importorskip("fastembed")
    emb = resolve_embedder("onnx")
    if not is_neural_embedder(emb):
        pytest.skip("ONNX fastembed model unavailable in offline test environment")

    eng = UnifiedMemoryEngine(tmp_path / "bge.db", vector=emb)
    try:
        eng.ingest_turn("I have been craving spicy Sichuan noodles and hotpot lately.", user_id="u1", session_id="s1", timestamp=100.0)
        eng.ingest_turn("We configured nginx reverse proxy timeouts to 60 seconds.", user_id="u1", session_id="s2", timestamp=200.0)
        # Zero lexical overlap semantic preference query!
        res = eng.recall("What kind of restaurant should I try for dinner tonight?", user_id="u1", reference_time=300.0)
        assert res["ranked"]
        assert "Sichuan" in res["ranked"][0]["plain"]
    finally:
        eng.close()


def test_complexity_gated_llm_query_planner_within_g4_budget(tmp_path):
    """Simple queries use 0 planner calls; complex queries use 1 planner call + 1 reader call (<=2 G4 budget)."""

    class CountingLiveLLM:
        def __init__(self):
            self.calls: list[str] = []

        def complete(self, prompt: str) -> str:
            self.calls.append(prompt[:40])
            if "memory retrieval query planner" in prompt:
                return json.dumps({
                    "sub_queries": ["favorite spicy restaurant", "preferred dessert"],
                    "expanded_terms": ["Sichuan", "gelato"],
                    "is_update": False,
                    "is_historical": False,
                })
            return json.dumps({
                "final_answer": "Sichuan food and gelato.",
                "claims": [{"text": "Sichuan", "evidence_ids": ["fact:turn:1"]}],
            })

    llm = CountingLiveLLM()
    eng = UnifiedMemoryEngine(tmp_path / "planner.db", llm=llm)
    try:
        eng.ingest_turn("I love spicy Sichuan food.", user_id="u1", session_id="s1", timestamp=100.0)
        eng.ingest_turn("My go-to dessert is pistachio gelato.", user_id="u1", session_id="s2", timestamp=200.0)

        # 1. Simple single-hop recall -> 0 LLM Planner calls!
        r_simple = eng.recall("Sichuan food", user_id="u1")
        assert r_simple["query_plan"].used_llm_planner is False
        assert len(llm.calls) == 0

        # 2. Complex multi-hop/aggregate answer -> 1 Planner call + 1 Reader call = 2 total (G4 <= 2)!
        ans = eng.answer("List all both food and dessert preferences I mentioned.", user_id="u1", reference_time=300.0)
        assert ans["query_plan"].used_llm_planner is True
        assert ans["llm_calls"] <= 2
        assert ans["llm_budget"] == 2
        texts = " ".join(item.get("plain", "") for item in ans["ranked"])
        assert "Sichuan" in texts and "gelato" in texts
    finally:
        eng.close()


def test_adaptive_turn_neighbor_window_expansion_and_generalized_supersede_belief_staleness(tmp_path):
    """Short/anaphoric top turn pulls turn+-1 context; generalized supersede marks derived belief stale."""
    eng = UnifiedMemoryEngine(tmp_path / "nb_sup.db")
    try:
        eng.ingest_turn("Should we deploy our gateway to Frankfurt or Tokyo?", user_id="u1", session_id="s1", timestamp=100.0)
        eng.ingest_turn("Yes, let's definitely go with that second one!", user_id="u1", session_id="s1", timestamp=110.0)
        ctx = eng.build_context("Where should we deploy our gateway?", user_id="u1", reference_time=200.0)
        assert "second one" in ctx["dynamic_memory"]

        # Generalized possessive_attr supersede + belief staleness cascade
        t_old = eng.ingest_turn("My primary database is PostgreSQL 15.", user_id="u2", session_id="s1", timestamp=1000.0)
        eng.store.insert_rule(
            user_id="u2",
            agent_id="default",
            session_id="s1",
            kind="belief",
            memory_type="fact",
            epistemic_scope="opinion",
            plain="User runs PostgreSQL 15.",
            source_turn_ids=[t_old["turn_id"]],
            timestamp=1010.0,
        )
        t_new = eng.ingest_turn("My primary database is now PostgreSQL 16.", user_id="u2", session_id="s2", timestamp=5000.0)
        assert f"turn:{t_old['turn_id']}" in t_new["superseded_fact_ids"]
        belief_rows = eng.store.conn.execute(
            "SELECT staleness_status, stale_reason FROM memory_rules WHERE user_id='u2' AND kind='belief'"
        ).fetchall()
        assert len(belief_rows) == 1
        assert belief_rows[0]["staleness_status"] == "stale"
        assert belief_rows[0]["stale_reason"] == "source_turn_superseded"
    finally:
        eng.close()


def test_strict_multi_gold_attribution_never_hides_partial_recall_miss():
    """Missing 2 of 3 required multi-hop gold turns MUST classify as recall_miss (partial_recall_miss)."""
    detail = classify_failure_detail(
        correct=False,
        unanswerable=False,
        gold_turns={"s1:0", "s2:0", "s3:0"},
        ingested_turns={"s1:0", "s2:0", "s3:0"},
        recalled_turns={"s1:0"},
        ranked_turns={"s1:0"},
        packed_turns={"s1:0"},
    )
    assert detail["bucket"] == "recall_miss"
    assert detail["sub_cause"] == "partial_recall_miss"

    # Full gold coverage reaching packed -> genuine reasoning_error
    full_ok = classify_failure(
        correct=False,
        unanswerable=False,
        gold_turns={"s1:0", "s2:0"},
        ingested_turns={"s1:0", "s2:0"},
        recalled_turns={"s1:0", "s2:0"},
        ranked_turns={"s1:0", "s2:0"},
        packed_turns={"s1:0", "s2:0"},
    )
    assert full_ok == "reasoning_error"

    # Unanswerable with distractor turns packed -> false_positive_distractor sub-cause
    fp = classify_failure_detail(
        correct=False,
        unanswerable=True,
        gold_turns=set(),
        ingested_turns={"s1:0"},
        recalled_turns={"s1:0"},
        ranked_turns={"s1:0"},
        packed_turns={"s1:0"},
    )
    assert fp["bucket"] == "reasoning_error"
    assert fp["sub_cause"] == "false_positive_distractor"

    summary = summarize_attribution([
        {"correct": False, "category": "multi-hop", "attribution": detail["bucket"], "attribution_sub_cause": detail["sub_cause"]},
        {"correct": False, "category": "abstention", "attribution": fp["bucket"], "attribution_sub_cause": fp["sub_cause"]},
    ])
    assert summary["by_sub_cause"]["partial_recall_miss"] == 1
    assert summary["by_sub_cause"]["false_positive_distractor"] == 1
