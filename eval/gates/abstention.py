"""Deterministic PASS/FAIL regression gate for unanswerable abstention & partial answering."""
from __future__ import annotations

import time
from typing import Any

from agentmem_core.core import UnifiedMemoryEngine
from eval.abstention_cohort import build_cases


def check_abstention_gate(*, seed: int = 42, groups_per_intent: int = 5) -> dict[str, Any]:
    """Verify ``UnifiedMemoryEngine.answer()`` refuses unsupported queries without over-refusing answerable ones."""
    started = time.perf_counter()
    cases = list(build_cases(seed=seed, groups_per_intent=groups_per_intent))

    counts = {
        "answerable_total": 0,
        "answerable_ok": 0,
        "unsupported_total": 0,
        "unsupported_abstained": 0,
        "partial_total": 0,
        "partial_ok": 0,
    }
    failures: list[str] = []

    for case in cases:
        engine = UnifiedMemoryEngine(":memory:")
        try:
            for turn in case["turns"]:
                engine.ingest_turn(
                    turn["text"],
                    user_id=turn["user_id"],
                    session_id=turn["session_id"],
                    timestamp=turn["timestamp"],
                    role=turn["role"],
                )
            ans = engine.answer(
                case["query"],
                user_id=case["user_id"],
                reference_time=case["timestamp"],
                token_budget=512,
            )
            abstained = bool(ans.get("abstained"))
            partial = bool(ans.get("partial"))
            outcome = case["outcome"]
            if outcome == "complete":
                counts["answerable_total"] += 1
                if not abstained:
                    counts["answerable_ok"] += 1
                else:
                    failures.append(f"false_refusal:{case['id']}")
            elif outcome == "unsupported":
                counts["unsupported_total"] += 1
                if abstained:
                    counts["unsupported_abstained"] += 1
                else:
                    failures.append(f"false_answer:{case['id']} ({case['variant']})")
            elif outcome == "partial":
                counts["partial_total"] += 1
                if partial and not abstained:
                    counts["partial_ok"] += 1
                else:
                    failures.append(f"partial_miss:{case['id']}")
        finally:
            engine.close()

    ans_rate = counts["answerable_ok"] / max(1, counts["answerable_total"])
    unsup_rate = counts["unsupported_abstained"] / max(1, counts["unsupported_total"])
    part_rate = counts["partial_ok"] / max(1, counts["partial_total"])
    passed = ans_rate >= 1.0 and unsup_rate >= 1.0 and part_rate >= 1.0

    return {
        "gate": "abstention",
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "metrics": {
            "cases": len(cases),
            "answerable_rate": round(ans_rate, 4),
            "unsupported_abstention_rate": round(unsup_rate, 4),
            "partial_accuracy": round(part_rate, 4),
        },
        "failures": failures[:20],
    }
