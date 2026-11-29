"""Six-bucket root-cause attribution for every failed QA item (strict full-evidence coverage)."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

ATTRIBUTION_BUCKETS = (
    "extraction_miss",
    "recall_miss",
    "ranking_drop",
    "assembly_truncation",
    "reasoning_error",
    "judge_noise",
)


def classify_failure(
    *,
    correct: bool,
    unanswerable: bool,
    gold_turns: Iterable[str],
    ingested_turns: Iterable[str],
    recalled_turns: Iterable[str],
    ranked_turns: Iterable[str],
    packed_turns: Iterable[str],
    borderline_judge: bool = False,
) -> str | None:
    """Map one failed QA item onto exactly one of the 6 pipeline failure buckets.

    Multi-evidence discipline: requires ALL ``gold_turns`` to survive each stage
    (so missing 2 of 3 required multi-hop/multi-session evidence turns is honestly
    attributed to ``recall_miss`` / ``ranking_drop`` / ``assembly_truncation`` rather
    than being misclassified as ``reasoning_error``).

    Returns ``None`` when ``correct`` is True.
    """
    if correct:
        return None
    if unanswerable:
        # Unanswerable / abstention / adversarial items fail when reader fails to abstain
        return "reasoning_error"

    gold = set(gold_turns)
    if not gold:
        return "judge_noise" if borderline_judge else "reasoning_error"

    ing = set(ingested_turns)
    rec = set(recalled_turns)
    rnk = set(ranked_turns)
    pck = set(packed_turns)

    if not (gold <= ing):
        return "extraction_miss"
    if not (gold <= rec):
        return "recall_miss"
    if not (gold <= rnk):
        return "ranking_drop"
    if not (gold <= pck):
        return "assembly_truncation"
    if borderline_judge:
        return "judge_noise"
    return "reasoning_error"


def classify_failure_detail(
    *,
    correct: bool,
    unanswerable: bool,
    gold_turns: Iterable[str],
    ingested_turns: Iterable[str],
    recalled_turns: Iterable[str],
    ranked_turns: Iterable[str],
    packed_turns: Iterable[str],
    borderline_judge: bool = False,
) -> dict[str, object]:
    """Return both primary 6-bucket label and granular sub-cause diagnostics."""
    bucket = classify_failure(
        correct=correct,
        unanswerable=unanswerable,
        gold_turns=gold_turns,
        ingested_turns=ingested_turns,
        recalled_turns=recalled_turns,
        ranked_turns=ranked_turns,
        packed_turns=packed_turns,
        borderline_judge=borderline_judge,
    )
    if bucket is None:
        return {"bucket": None, "sub_cause": None}
    if unanswerable:
        pck = set(packed_turns)
        return {
            "bucket": bucket,
            "sub_cause": "false_positive_distractor" if pck else "ungrounded_hallucination",
        }
    gold = set(gold_turns)
    if bucket == "recall_miss":
        hits = len(gold & set(recalled_turns))
        return {"bucket": bucket, "sub_cause": "full_recall_miss" if hits == 0 else "partial_recall_miss"}
    if bucket == "ranking_drop":
        hits = len(gold & set(ranked_turns))
        return {"bucket": bucket, "sub_cause": "full_ranking_drop" if hits == 0 else "partial_ranking_drop"}
    if bucket == "assembly_truncation":
        hits = len(gold & set(packed_turns))
        return {"bucket": bucket, "sub_cause": "full_truncation" if hits == 0 else "partial_truncation"}
    return {"bucket": bucket, "sub_cause": bucket}


def summarize_attribution(rows: list[dict]) -> dict:
    """Aggregate 6-bucket attribution counts, shares, and granular sub-causes over evaluated QA items."""
    wrong = [r for r in rows if not r.get("correct")]
    counts = Counter(r.get("attribution") for r in wrong if r.get("attribution"))
    sub_counts = Counter(r.get("attribution_sub_cause") for r in wrong if r.get("attribution_sub_cause"))
    total_wrong = len(wrong)
    by_bucket = {
        bucket: {
            "count": int(counts.get(bucket, 0)),
            "share_of_errors": round(counts.get(bucket, 0) / total_wrong, 4) if total_wrong else 0.0,
        }
        for bucket in ATTRIBUTION_BUCKETS
    }
    by_category: dict[str, dict[str, int]] = {}
    for row in wrong:
        cat = str(row.get("category") or "unknown")
        bucket = str(row.get("attribution") or "reasoning_error")
        by_category.setdefault(cat, {b: 0 for b in ATTRIBUTION_BUCKETS})
        by_category[cat][bucket] = by_category[cat].get(bucket, 0) + 1
    return {
        "total_questions": len(rows),
        "total_wrong": total_wrong,
        "by_bucket": by_bucket,
        "by_sub_cause": {k: int(v) for k, v in sorted(sub_counts.items())},
        "by_category": by_category,
    }
