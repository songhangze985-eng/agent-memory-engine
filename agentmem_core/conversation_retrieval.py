"""Bounded lexical retrieval for the conversation ledger."""

import json

from agentmem_core.identifiers import extract_identifiers
from agentmem_core.textutil import tokenize_for_fts, trim_to_token_budget


# Favor exact wording and expand common operational concepts without calling a model.
_ALIASES = (
    ("夜间", "晚班", "夜班", "night shift", "overnight"),
    ("值守", "守护", "值班", "on call", "on duty"),
    ("交接", "移交", "接手", "handoff", "handover"),
    ("发版", "上线", "发布", "launch", "rollout", "release"),
    ("彩排", "演练", "rehearsal", "dry run"),
    ("验收", "签收", "acceptance", "signoff"),
    ("撤回", "取消", "撤销", "revoke", "cancel"),
    ("复核", "复审", "二次审核", "second review", "double check"),
    ("合同", "协议", "合同书", "agreement", "contract"),
    ("盖章", "加印", "签章", "盖印", "stamp", "seal"),
)


def _terms(text):
    tokens = tuple(dict.fromkeys(tokenize_for_fts(text).split()))
    return tuple(term for term in tokens if len(term) > 1) or tokens


def search_terms(query):
    terms = _terms(query)
    literal = (item.ident_norm for item in extract_identifiers(query) if item.ident_norm in terms)
    exact = tuple(dict.fromkeys((*literal, *terms[:10], *terms[-10:])))[:20]
    normalized = query.casefold()
    expanded = dict.fromkeys(
        term
        for family in _ALIASES if any(alias in normalized for alias in family)
        for alias in family
        for term in _terms(alias) if term not in exact
    )
    return [*((term, 2) for term in exact), *((term, 1) for term in list(expanded)[:12])]


def lexical_score(terms, *, column="search_text"):
    expression = " + ".join(f"CASE WHEN {column} LIKE ? ESCAPE '!' THEN {weight} ELSE 0 END" for _, weight in terms)
    escaped = (term.replace("!", "!!").replace("%", "!%").replace("_", "!_") for term, _ in terms)
    return expression or "0 * revision", tuple(f"% {term} %" for term in escaped)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def pack_context(role, profile, memories, history, recent, token_budget, *, count):
    packet = {"role": role, "profile": [], "memories": [], "history": [], "messages": []}
    serialized = canonical_json(packet)
    if count(serialized) > token_budget:
        raise ValueError("token budget cannot fit the role configuration")

    def add(section, item, *, limit=token_budget):
        nonlocal serialized
        items = packet[section]
        index = sum(turn["seq"] < item["seq"] for turn in items) if section == "messages" else len(items)
        items.insert(index, item)
        candidate = canonical_json(packet)
        if count(candidate) <= limit:
            serialized = candidate
            return True
        items.pop(index)
        return False

    def excerpt(text, length):
        # The last clause often carries the actual request.
        half = length // 2
        if half == 0:
            return text[-length:] if length else ""
        return f"{text[:length - half]} … {text[-half:]}"

    def add_excerpt(section, item, field, limit):
        record = {**item, "truncated": True}
        original = record[field]

        def cost(prefix):
            candidate = {**record, field: excerpt(original, len(prefix))}
            return count(canonical_json({**packet, section: [*packet[section], candidate]}))

        shortened = trim_to_token_budget(original, limit, cost)
        if shortened:
            add(section, {**record, field: excerpt(original, len(shortened))}, limit=limit)

    latest_user = next((turn for turn in recent if turn["agent_id"] is None), None)
    priority_history = history[0] if not latest_user and history and history[0]["agent_id"] is None else None
    if priority_history:
        add("history", priority_history)
    if recent:
        latest = latest_user or recent[0]
        base_tokens = count(serialized)
        latest_budget = base_tokens + (token_budget - base_tokens) * 2 // 3 if (memories or history) else token_budget
        if count(latest["text"]) <= 64:
            latest_budget = token_budget
        if not add("messages", latest, limit=latest_budget) and "decision_tool" not in latest:
            # Keep a useful prefix of the newest turn when it alone exceeds the budget.
            add_excerpt("messages", latest, "text", latest_budget)
    for memory in memories:
        if not add("memories", memory):
            add_excerpt("memories", memory, "value", token_budget)
    for field in profile:
        add("profile", field)
    for turn in history:
        if turn not in packet["history"]:
            add("history", turn)
    for message in recent:
        if message is not latest:
            add("messages", message)
    return packet, serialized
