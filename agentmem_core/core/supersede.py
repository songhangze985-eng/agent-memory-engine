"""Slot-level supersede tracking & relative occurrence date resolution (Milestone M2)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from agentmem_core.core.text import stem_terms

_DAY = 86400.0
_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
    "a": "1", "an": "1", "once": "1", "twice": "2",
}
_NUM_WORD_PAT = "|".join(sorted(_NUM_WORDS, key=len, reverse=True))
_NUM_EXPR = rf"(?:\d+(?:\.\d+)?|{ _NUM_WORD_PAT })"

# Relative time offset patterns relative to mention_time
_REL_TODAY = re.compile(
    r"\b(?:today|tonight|this\s+morning|this\s+afternoon|this\s+evening|"
    r"just\s+(?:finished|attended|read|bought|got|started|returned|came\s+back|completed))\b|今天|今晚",
    re.I,
)
_REL_YESTERDAY = re.compile(r"\byesterday\b|昨天", re.I)
_REL_DAYS_AGO = re.compile(rf"\b({_NUM_EXPR})\s+days?\s+ago\b|(\d+)\s*天前", re.I)
_REL_WEEKS_AGO = re.compile(rf"\b(?:about\s+)?({_NUM_EXPR})\s+weeks?\s+ago\b|(\d+)\s*周前", re.I)
_REL_MONTHS_AGO = re.compile(rf"\b(?:about\s+)?(?:for\s+the\s+past\s+)?({_NUM_EXPR})\s+months?(?:\s+ago)?\b|(\d+)\s*个月前", re.I)
_REL_YEARS_AGO = re.compile(rf"\b(?:about\s+)?(?:for\s+the\s+past\s+)?({_NUM_EXPR})\s+years?(?:\s+ago)?\b|(\d+)\s*年前", re.I)
_REL_LAST_WEEK = re.compile(r"\blast\s+week\b|上周", re.I)
_REL_LAST_MONTH = re.compile(r"\blast\s+month\b|上个月", re.I)

# Explicit conversational state slot extractors (high precision — English + Chinese)
_SLOT_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("residence", re.compile(r"\b(?:moved to|relocated to|(?:now |currently )?live in|living in)\s+([A-Z][A-Za-z\s.-]{1,35}?)(?=[.,;!?\n]|$|\s+(?:and|with|for|since|last|this))", re.I)),
    ("residence", re.compile(r"(?:搬到|搬去|现居|住在)([\u4e00-\u9fa5A-Za-z0-9]{2,16})")),
    ("employer", re.compile(r"\b(?:started a new job at|switched jobs to|now work(?:ing)? at|working at)\s+([A-Z][A-Za-z0-9&\s.-]{1,35}?)(?=[.,;!?\n]|$|\s+(?:as|in|on|since))", re.I)),
    ("employer", re.compile(r"(?:入职|跳槽到|换工作到|在)([\u4e00-\u9fa5A-Za-z0-9]{2,16})(?:工作|上班)")),
    ("weight_lost", re.compile(rf"\blost\s+({_NUM_EXPR})\s*(pounds?|lbs?|kg|kilograms?|斤|公斤)\b", re.I)),
    ("coffee_limit", re.compile(rf"\b(?:limit(?:ed)?\s+(?:myself\s+)?to|cut\s+(?:back|down)\s+to|increased\s+(?:my\s+)?limit\s+to|up\s+to)\s+({_NUM_EXPR})\s+cups?\s+of\s+coffee\b", re.I)),
    ("favorite", re.compile(r"\bmy\s+(?:new\s+|current\s+)?favorite\s+([a-z]{3,20})\s+is\s+([A-Za-z0-9\s'&-]{2,40}?)(?=[.,;!?\n]|$)", re.I)),
    ("budget_scoped", re.compile(r"([\u4e00-\u9fa5A-Za-z0-9]{2,12})的预算(?:改为|调整为|是|为)\s*\$?\s*(\d[\d,.]*)")),
    ("budget", re.compile(r"(?:预算(?:改为|调整为|是|为)|budget\s+(?:is|now|updated\s+to|changed\s+to))\s*\$?\s*(\d[\d,.]*)", re.I)),
    ("schedule_zh", re.compile(r"(?:每周([一二三四五六日天][^，。！？,!?]{0,8}?)(?:开|进行)([\u4e00-\u9fa5]{2,6})|([\u4e00-\u9fa5]{2,6})(?:改到|改成|改为|调整到|改在)([周每][一二三四五六日天][^，。！？,!?]{0,8}))")),
    ("schedule", re.compile(r"\b(?:moved|rescheduled|changed)\s+(?:the\s+|my\s+)?([a-z\s]{3,24}?)\s+to\s+([A-Za-z0-9:\s,]{2,28}?)(?=[.,;!?\n]|$)", re.I)),
    ("role_title", re.compile(r"\b(?:promoted\s+to|now\s+(?:a|an|the)\s+|became\s+(?:a|an|the)\s+)([A-Za-z][A-Za-z0-9\s/-]{2,36}?)(?=[.,;!?\n]|$|\s+(?:at|in|on|last|this|since))", re.I)),
    ("role_title", re.compile(r"(?:晋升为|升职为|现在职位是|岗位改成)([\u4e00-\u9fa5A-Za-z0-9\s/-]{2,24})")),
    ("possessive_attr", re.compile(r"\bmy\s+(?:new\s+|current\s+|updated\s+)?([a-z][a-z\s_-]{2,22}?)\s+is\s+(?:now\s+)?([A-Za-z0-9$€£¥][A-Za-z0-9\s.$€£¥'&/-]{1,36}?)(?=[.,;!?\n]|$)", re.I)),
    ("possessive_attr", re.compile(r"(?:我的|目前)([\u4e00-\u9fa5A-Za-z0-9]{2,12})(?:换成了|改成了|升级为|现在是)([\u4e00-\u9fa5A-Za-z0-9._\s-]{2,24})")),
    ("metric_update", re.compile(rf"\b(?:increased|decreased|raised|lowered|updated|changed)\s+(?:my\s+|the\s+)?([a-z][a-z\s_-]{{2,22}}?)\s+(?:from\s+[^.,;!?]{{1,20}}\s+)?to\s+\$?({_NUM_EXPR}(?:\s*[a-zA-Z%]+)?)\b", re.I)),
    ("vehicle_device", re.compile(r"\b(?:sold\s+my\s+[^.,;!?]{2,28}\s+and\s+(?:bought|got)|replaced\s+my\s+[^.,;!?]{2,28}\s+with|upgraded\s+my\s+([a-z]{3,16})\s+to)\s+(?:a\s+|an\s+|the\s+)?([A-Za-z0-9][A-Za-z0-9\s-]{2,32}?)(?=[.,;!?\n]|$)", re.I)),
)

# High-precision personal countable-state update template ("watched 4 MCU films", "tried four different Korean restaurants")
_COUNT_STATE_RE = re.compile(
    rf"\b(?:i(?:'ve| have)|my)\s+(?:actually\s+|just\s+|recently\s+|now\s+|currently\s+)?"
    rf"(?:watched|tried|read|visited|finished|completed|adopted|collected|run|ran)\s+"
    rf"(?:about\s+|around\s+|over\s+|up\s+to\s+)?({_NUM_EXPR})\s+"
    rf"(?:different\s+|new\s+|more\s+|total\s+)?([a-zA-Z][a-zA-Z0-9-]*(?:\s+[a-zA-Z][a-zA-Z0-9-]*){{0,2}})",
    re.I,
)
_SWITCH_RE = re.compile(
    r"\b(?:switched|upgraded)\s+(?:from\s+[^.,;!?]{2,30}\s+)?to\s+(?:a\s+|an\s+|the\s+)?([A-Za-z0-9][A-Za-z0-9\s-]{2,32}?)(?=[.,;!?\n]|$|\s+(?:for|because|since|recently))",
    re.I,
)
_UNIT_GENERIC = frozenset({"one", "ones", "thing", "things", "time", "times", "day", "days", "week", "weeks", "month", "months", "year", "years", "minute", "minutes", "hour", "hours", "lot", "few", "couple"})


@dataclass(frozen=True)
class ExtractedSlot:
    slot_key: str
    slot_value: str
    numeric_value: float | None = None


def _parse_num(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = raw.strip().casefold().replace(",", "")
    if cleaned in _NUM_WORDS:
        return float(_NUM_WORDS[cleaned])
    try:
        return float(cleaned)
    except ValueError:
        return None


def resolve_relative_occurrence(text: str, mention_ts: float | None) -> float | None:
    """Resolve relative event expressions (e.g. 'today', 'yesterday', '3 weeks ago') against ``mention_ts``."""
    if not text or mention_ts is None:
        return None
    ts = float(mention_ts)
    if _REL_YESTERDAY.search(text):
        return ts - 1.0 * _DAY
    if m := _REL_DAYS_AGO.search(text):
        n = _parse_num(m.group(1) or m.group(2))
        if n is not None and 0 < n <= 3650:
            return ts - n * _DAY
    if m := _REL_WEEKS_AGO.search(text):
        n = _parse_num(m.group(1) or m.group(2))
        if n is not None and 0 < n <= 520:
            return ts - n * 7.0 * _DAY
    if m := _REL_MONTHS_AGO.search(text):
        n = _parse_num(m.group(1) or m.group(2))
        if n is not None and 0 < n <= 240:
            return ts - n * 30.0 * _DAY
    if m := _REL_YEARS_AGO.search(text):
        n = _parse_num(m.group(1) or m.group(2))
        if n is not None and 0 < n <= 100:
            return ts - n * 365.0 * _DAY
    if _REL_LAST_WEEK.search(text):
        return ts - 7.0 * _DAY
    if _REL_LAST_MONTH.search(text):
        return ts - 30.0 * _DAY
    if _REL_TODAY.search(text):
        return ts
    return None


def _canonical_noun_head(phrase: str, full_text: str) -> str | None:
    """Produce a stable canonical slot suffix from a counted noun phrase (handling 'ones' via context)."""
    words = [w.casefold() for w in re.findall(r"[A-Za-z0-9]+", phrase)]
    useful = [w for w in words if w not in _UNIT_GENERIC and len(w) >= 2]
    if not useful:
        # Resolve anaphoric 'different ones' (e.g. 'Korean restaurants ... tried four different ones')
        ctx_stems = sorted(stem_terms(full_text))
        # Drop pure verb/filler stems to keep distinctive domain nouns
        ctx_useful = [s for s in ctx_stems if len(s) >= 4 and s not in {"tri", "differ", "recent", "actual", "think", "realli", "great", "good"}]
        if len(ctx_useful) >= 2:
            return "_".join(ctx_useful[:3])
        return None
    stems = sorted(stem_terms(" ".join(useful)))
    return "_".join(stems[:2]) if stems else None


def extract_state_slot(text: str, speaker: str | None = None) -> ExtractedSlot | None:
    """Extract canonical ``(slot_key, slot_value)`` for conversational state updates."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    subj = (speaker or "user").strip().casefold()

    for kind, pattern in _SLOT_PATTERNS:
        m = pattern.search(cleaned)
        if not m:
            continue
        if kind == "favorite":
            cat = m.group(1).strip().casefold()
            val = m.group(2).strip().casefold()
            return ExtractedSlot(f"{subj}:favorite:{cat}", val)
        if kind == "budget_scoped":
            topic = m.group(1).strip().casefold()
            val = m.group(2).strip().casefold()
            return ExtractedSlot(f"{subj}:budget:{topic}", val, numeric_value=_parse_num(val))
        if kind == "schedule_zh":
            if m.group(1) and m.group(2):
                val, item = f"周{m.group(1).strip()}", m.group(2).strip()
            else:
                item, val = m.group(3).strip(), m.group(4).strip()
            item = re.sub(r"^(?:本周|这周|下周|本次|这次|团队|公司|部门)+", "", item) or item
            return ExtractedSlot(f"{subj}:schedule:{item}", val)
        if kind == "schedule":
            item = "_".join(sorted(stem_terms(m.group(1)))[:2]) or "event"
            val = m.group(2).strip().casefold()
            return ExtractedSlot(f"{subj}:schedule:{item}", val)
        if kind == "weight_lost":
            num = _parse_num(m.group(1))
            unit = m.group(2).casefold()
            return ExtractedSlot(f"{subj}:weight_lost", f"{num or m.group(1)} {unit}", numeric_value=num)
        if kind == "coffee_limit":
            num = _parse_num(m.group(1))
            return ExtractedSlot(f"{subj}:coffee_limit", str(num or m.group(1)), numeric_value=num)
        if kind in {"possessive_attr", "metric_update"}:
            attr_stems = sorted(stem_terms(m.group(1)))[:2]
            if not attr_stems:
                continue
            attr = "_".join(attr_stems)
            val = m.group(2).strip().casefold()
            if val in {"a", "an", "the", "good", "bad", "great", "nice", "fine", "okay", "ok"}:
                continue
            return ExtractedSlot(f"{subj}:attr:{attr}", val, numeric_value=_parse_num(val.split()[0]))
        if kind == "vehicle_device":
            cat = "_".join(sorted(stem_terms(m.group(1)))[:1]) if m.group(1) else "item"
            val = m.group(2).strip().casefold()
            return ExtractedSlot(f"{subj}:owned:{cat}", val)
        val = m.group(1).strip().casefold()
        return ExtractedSlot(f"{subj}:{kind}", val, numeric_value=_parse_num(val))

    # Countable personal progress/tally statements ("watched 4 MCU films", "tried four different ones")
    if m := _COUNT_STATE_RE.search(cleaned):
        num = _parse_num(m.group(1))
        noun = _canonical_noun_head(m.group(2), cleaned)
        if num is not None and noun:
            return ExtractedSlot(f"{subj}:count:{noun}", str(int(num) if num.is_integer() else num), numeric_value=num)

    # Explicit switch / upgrade statements ("switched to dark roast")
    if m := _SWITCH_RE.search(cleaned):
        val = m.group(1).strip().casefold()
        ctx = sorted(s for s in stem_terms(cleaned) if s not in stem_terms(val) and len(s) >= 4)[:2]
        if ctx:
            return ExtractedSlot(f"{subj}:switch:{'_'.join(ctx)}", val)

    return None


class SlotSupersedeTracker:
    """Tracks canonical state slots directly on ``raw_turns`` (zero extra side tables)."""

    def __init__(self, store):
        self.store = store

    def superseded_fact_ids(self, *, user_id: str = "default", agent_id: str | tuple[str, ...] | list[str] = "default") -> set[str]:
        from agentmem_core.storage.raw_first import _agent_sql

        a_clause, a_args = _agent_sql(agent_id)
        trows = self.store.conn.execute(
            f"SELECT turn_id FROM raw_turns WHERE user_id=? AND {a_clause} AND status='superseded'",
            (user_id, *a_args),
        ).fetchall()
        return {f"turn:{int(r['turn_id'])}" for r in trows}

    def superseding_fact_ids(self, *, user_id: str = "default", agent_id: str | tuple[str, ...] | list[str] = "default") -> set[str]:
        from agentmem_core.storage.raw_first import _agent_sql

        a_clause, a_args = _agent_sql(agent_id)
        trows = self.store.conn.execute(
            f"""SELECT DISTINCT superseded_by FROM raw_turns
                WHERE user_id=? AND {a_clause} AND superseded_by IS NOT NULL""",
            (user_id, *a_args),
        ).fetchall()
        return {f"turn:{int(r['superseded_by'])}" for r in trows if r["superseded_by"] is not None}

    def chain_for_facts(self, fact_ids: list[str], *, user_id: str = "default", agent_id: str | tuple[str, ...] | list[str] = "default") -> dict[str, list[dict]]:
        """Return ordered slot-revision chains ``slot_key -> [oldest..newest]`` touching any of ``fact_ids``."""
        from agentmem_core.storage.raw_first import _agent_sql

        ids = list(dict.fromkeys(fact_ids))
        if not ids:
            return {}
        a_clause, a_args = _agent_sql(agent_id)
        chains: dict[str, list[dict]] = {}
        turn_ids = [
            int(i.split(":", 1)[1])
            for i in ids
            if isinstance(i, str) and i.startswith("turn:") and i.split(":", 1)[1].isdigit()
        ]
        if turn_ids:
            ph = ",".join("?" for _ in turn_ids)
            tslots = self.store.conn.execute(
                f"""SELECT DISTINCT slot_key FROM raw_turns
                    WHERE user_id=? AND {a_clause} AND slot_key IS NOT NULL AND turn_id IN ({ph})""",
                (user_id, *a_args, *turn_ids),
            ).fetchall()
            for srow in tslots:
                skey = srow["slot_key"]
                members = self.store.conn.execute(
                    f"""SELECT turn_id, text, event_ts, mention_time, occurrence_start, status, slot_key, slot_value, superseded_by
                        FROM raw_turns
                        WHERE user_id=? AND {a_clause} AND slot_key=? AND status != 'deleted'
                        ORDER BY COALESCE(occurrence_start, event_ts) ASC, turn_id ASC""",
                    (user_id, *a_args, skey),
                ).fetchall()
                if len(members) >= 2:
                    chains[skey] = [
                        {
                            "fact_id": f"turn:{int(m['turn_id'])}",
                            "plain": m["text"],
                            "event_time_start": float(m["event_ts"]),
                            "event_ts": float(m["occurrence_start"] if m["occurrence_start"] is not None else m["event_ts"]),
                            "status": m["status"],
                            "slot_key": m["slot_key"],
                            "slot_value": m["slot_value"],
                            "source_turn_ids": [int(m["turn_id"])],
                        }
                        for m in members
                    ]
        return chains
