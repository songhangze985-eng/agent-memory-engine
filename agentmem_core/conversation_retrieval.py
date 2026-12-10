"""Bounded lexical retrieval for the conversation ledger."""

import json

from agentmem_core.textutil import tokenize_for_fts, trim_to_token_budget


# Favor exact wording and expand common operational concepts without calling a model.
_ALIASES = (
    ("夜间", "晚班", "夜班", "night shift", "overnight"),
    ("值守", "守护", "值班", "on call", "on duty"),
    ("交接", "移交", "接手", "handoff", "handover"),
    ("发版", "上线", "发布", "rollout", "release"),
    ("撤回", "取消", "撤销", "revoke", "cancel"),
    ("复核", "复审", "二次审核", "second review", "double check"),
    ("合同", "协议", "合同书", "agreement", "contract"),
    ("盖章", "加印", "签章", "盖印", "stamp", "seal"),
)


def _terms(text):
    tokens = tuple(dict.fromkeys(tokenize_for_fts(text).split()))
    return tuple(term for term in tokens if len(term) > 1) or tokens


def search_terms(query):
    exact = _terms(query)[:20]
    normalized = query.casefold()
    expanded = dict.fromkeys(
        term
        for family in _ALIASES if any(alias in normalized for alias in family)
        for alias in family
        for term in _terms(alias) if term not in exact
    )
    return [*((term, 2) for term in exact), *((term, 1) for term in list(expanded)[:12])]


def lexical_score(terms):
    expression = " + ".join(f"CASE WHEN search_text LIKE ? ESCAPE '!' THEN {weight} ELSE 0 END" for _, weight in terms)
    escaped = (term.replace("!", "!!").replace("%", "!%").replace("_", "!_") for term, _ in terms)
    return expression or "0 * revision", tuple(f"% {term} %" for term in escaped)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def pack_context(role, profile, memories, history, recent, token_budget, *, count):
    packet = {"role": role, "profile": [], "memories": [], "history": [], "messages": []}
    serialized = canonical_json(packet)
    if count(serialized) > token_budget:
        raise ValueError("token budget cannot fit the role configuration")

    def add(section, item, *, prepend=False, limit=token_budget):
        nonlocal serialized
        items = packet[section]
        index = 0 if prepend else len(items)
        items.insert(index, item)
        candidate = canonical_json(packet)
        if count(candidate) <= limit:
            serialized = candidate
            return True
        items.pop(index)
        return False

    if recent:
        base_tokens = count(serialized)
        latest_budget = base_tokens + (token_budget - base_tokens) * 2 // 3 if (memories or history) else token_budget
        if count(recent[0]["text"]) <= 64:
            latest_budget = token_budget
        if not add("messages", recent[0], limit=latest_budget) and "decision_tool" not in recent[0]:
            # Keep a useful prefix of the newest turn when it alone exceeds the budget.
            latest = {**recent[0], "truncated": True}
            original = latest["text"]

            def excerpt(prefix):
                # The last clause often carries the actual request.
                length = len(prefix)
                half = length // 2
                if half == 0:
                    return original[-length:] if length else ""
                return f"{original[:length - half]} … {original[-half:]}"

            def count_with_latest(text):
                candidate = {**packet, "messages": [{**latest, "text": excerpt(text)}]}
                return count(canonical_json(candidate))

            shortened = trim_to_token_budget(original, latest_budget, count_with_latest)
            if shortened:
                add("messages", {**latest, "text": excerpt(shortened)}, limit=latest_budget)
    for memory in memories:
        add("memories", memory)
    for field in profile:
        add("profile", field)
    for turn in history:
        add("history", turn)
    for message in recent[1:]:
        add("messages", message, prepend=True)
    return packet, serialized
