"""Small text helpers shared by routing, distance, and eval."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Callable

_CN_NUM = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def tokenize(text: str) -> set[str]:
    """Spec router tokenization: word-ish spans, including CJK."""
    return set(re.findall(r"[\w\u4e00-\u9fa5]+", text or ""))


def char_bigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", text or "")
    if len(compact) < 2:
        return set(compact)
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def estimate_tokens(text: str) -> int:
    """CJK character ≈ 1 token; other characters ≈ 4 per token."""
    return (token_units(text) + 3) // 4


def token_units(text: str) -> int:
    """Count quarter-token units so concatenation rounds only once."""
    return len(text) + 3 * len(re.findall(r"[\u4e00-\u9fff]", text)) if text else 0


TokenCounter = Callable[[str], int]


def resolve_token_counter(tokenizer: Any = None) -> tuple[TokenCounter, str]:
    """Resolve a target token counter from ``None`` (heuristic), a callable, a tokenizer object, or a tiktoken name."""
    if tokenizer is None:
        return estimate_tokens, "heuristic_char_v1"
    if callable(tokenizer) and not hasattr(tokenizer, "encode"):
        name = getattr(tokenizer, "__name__", type(tokenizer).__name__)

        def _call(text: str) -> int:
            return int(tokenizer(text)) if text else 0

        return _call, str(name)
    if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        name = getattr(tokenizer, "name", type(tokenizer).__name__)

        def _enc(text: str) -> int:
            return len(tokenizer.encode(text)) if text else 0

        return _enc, str(name)
    if isinstance(tokenizer, str):
        spec = tokenizer.strip()
        if not spec or spec == "heuristic":
            return estimate_tokens, "heuristic_char_v1"
        raw_name = spec.split(":", 1)[1] if spec.startswith("tiktoken:") else spec
        try:
            import tiktoken  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(f"Tokenizer {tokenizer!r} requires optional dependency 'tiktoken'") from exc
        try:
            enc = tiktoken.encoding_for_model(raw_name)
        except KeyError:
            enc = tiktoken.get_encoding(raw_name)
        return (lambda text: len(enc.encode(text)) if text else 0), f"tiktoken:{enc.name}"
    raise TypeError(f"unsupported tokenizer specification: {type(tokenizer).__name__}")


def trim_to_token_budget(text: str, max_tokens: int, counter: TokenCounter = estimate_tokens) -> str:
    """Hard-trim ``text`` so ``counter(result) <= max_tokens`` is strictly guaranteed."""
    if not text or max_tokens <= 0:
        return ""
    if counter(text) <= max_tokens:
        return text
    # Prefer keeping intact leading lines before falling back to character binary search
    lines = text.splitlines()
    if len(lines) > 1:
        lo_l, hi_l = 0, len(lines)
        while lo_l < hi_l:
            mid = (lo_l + hi_l + 1) // 2
            candidate = "\n".join(lines[:mid]).rstrip()
            if counter(candidate) <= max_tokens:
                lo_l = mid
            else:
                hi_l = mid - 1
        if lo_l > 0:
            return "\n".join(lines[:lo_l]).rstrip()
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter(text[:mid].rstrip()) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip()


# 第N次 … 之前/以前. One phrase so time parsing and revision travel stay aligned.
ORDINAL_PHRASE = re.compile(r"第\s*([\d一二两三四五六七八九十]+)\s*次")
_BEFORE_CN = re.compile(ORDINAL_PHRASE.pattern + r".{0,12}(?:之前|以前)")


def parse_cn_number(raw: str) -> int:
    """Arabic digits, or a Chinese numeral from 0 through 99. Anything else is 1."""
    if raw.isdigit():
        return int(raw)
    if raw in _CN_NUM:
        return _CN_NUM[raw]
    if len(raw) < 2 or raw.count("十") != 1 or any(char not in _CN_NUM for char in raw):
        return 1
    tens_text, ones_text = raw.split("十")
    if len(tens_text) > 1 or len(ones_text) > 1:
        return 1
    tens = _CN_NUM[tens_text] if tens_text else 1
    ones = _CN_NUM[ones_text] if ones_text else 0
    return tens * 10 + ones


def parse_before_ordinal(query: str) -> int | None:
    """Revision before 第N次 … 之前/以前, or None when that phrase is absent."""
    match = _BEFORE_CN.search(query or "")
    if not match:
        return None
    return max(0, parse_cn_number(match.group(1)) - 1)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"[。！？!\n]+", text or "")
    return [part.strip() for part in parts if part.strip()]


_STEP_TAG = re.compile(r"\[step(?:\s+|:\s*)(\d+)\]", re.I)


def strip_step_tags(text: str) -> str:
    return _STEP_TAG.sub("", text).strip()


def normalize_entity(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw).strip()
    prefix, separator, value = text.partition(":")
    if separator and prefix.strip().casefold() in {"实体", "人物", "类目", "话题", "禁忌", "事件", "地点",
                                            "entity", "person", "category", "topic", "tag", "place", "event"}:
        text = value
    return re.sub(r"\s+", "", text).casefold()


def tokenize_for_fts(text: str, *, legacy=False) -> str:
    terms = []
    pattern = r"[\u3400-\u9fff]+|[A-Za-z0-9_.\-/]+" if legacy else r"[\u3400-\u9fff]+|[A-Za-z0-9_.\-/@#+:]+"
    for token in re.findall(pattern, strip_step_tags(text)):
        if "\u3400" <= token[0] <= "\u9fff":
            terms.extend(token)
            terms.extend(token[index:index + 2] for index in range(len(token) - 1))
        else:
            token = token.strip(".-/" if legacy else ".-:").lower()
            if any(char.isalnum() for char in token):
                terms.append(token)
    return " ".join(terms)


def step_ids_in(text: str) -> list[int]:
    """Preserve first-seen order of ``[step N]`` markers."""
    found: list[int] = []
    for match in _STEP_TAG.finditer(text or ""):
        step = int(match.group(1))
        if step not in found:
            found.append(step)
    return found


def merge_step_ids(*groups) -> list[int]:
    found: list[int] = []
    for group in groups:
        for step in group or []:
            step = int(step)
            if step not in found:
                found.append(step)
    return found


def ensure_step_tags(text: str, ids) -> str:
    """Make sure every source step id appears as a ``[step N]`` tag in text."""
    raw = text or ""
    missing = [int(step) for step in (ids or []) if f"[step {int(step)}]" not in raw]
    if not missing:
        return raw
    prefix = " ".join(f"[step {step}]" for step in missing)
    return f"{prefix} {raw}".strip()
