"""Unified consolidation orchestrator: entity disambiguation, supersede, belief distillation & L0 rebuild."""
from __future__ import annotations

import time

from agentmem_core.core.dreaming import dream_beliefs
from agentmem_core.core.episodes import EpisodeLog
from agentmem_core.core.facts import UnifiedFactLedger


def run_consolidation(
    engine,
    episodes: EpisodeLog,
    ledger: UnifiedFactLedger,
    *,
    user_id: str = "default",
    agent_id: str = "default",
    min_new_facts: int = 8,
    force: bool = False,
    timestamp: float | None = None,
) -> dict:
    """Run Raw-First M4 evidence-backed belief dreaming directly into ``memory_rules``."""
    now = engine._now() if timestamp is None else float(timestamp)
    if not force and min_new_facts > 0:
        row = engine.store.conn.execute(
            "SELECT count(*) AS cnt FROM raw_turns WHERE user_id=? AND agent_id=? AND status='active' AND role!='system'",
            (user_id, agent_id),
        ).fetchone()
        active_cnt = int(row["cnt"]) if row else 0
        if active_cnt < min_new_facts:
            return {
                "skipped": True,
                "observation_ids": [],
                "belief_ids": [],
                "belief_mode": "skipped",
                "belief_count": 0,
            }

    dream_res = dream_beliefs(
        engine,
        ledger,
        user_id=user_id,
        agent_id=agent_id,
        timestamp=now,
    )
    return {
        "skipped": False,
        "observation_ids": [],
        "belief_ids": dream_res["belief_ids"],
        "belief_mode": dream_res["mode"],
        "belief_count": dream_res["count"],
    }


def rebuild_from_episodes(
    unified_engine,
    *,
    user_id: str = "default",
    agent_id: str = "default",
    session_id: str | None = None,
) -> dict:
    """Rebuild all derived facts and views cleanly from the L0 episode log (source of truth)."""
    records = list(
        unified_engine.episodes.iter_episodes(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
    )
    replayed = 0
    for rec in records:
        if rec.role == "system" and (rec.metadata or {}).get("kind") == "rule":
            continue
        unified_engine.ingest_turn(
            rec.text,
            user_id=rec.user_id,
            agent_id=rec.agent_id,
            session_id=rec.session_id,
            role=rec.role,
            timestamp=rec.timestamp,
            mention_time=rec.timestamp,
            speaker=rec.speaker,
            metadata=rec.metadata,
        )
        replayed += 1
    return {"replayed_episodes": replayed, "source": "L0_jsonl_gz"}
