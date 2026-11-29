"""High-confidence secret redaction for Raw-First ingestion (zero false positives on normal text/code)."""
from __future__ import annotations

import re

REDACTED_TOKEN = "[REDACTED_SECRET]"

_PLACEHOLDER_RE = re.compile(
    r"^(?:changeme|example|dummy|placeholder|your[_-]?|xxx+|test[_-]?key|\*+|\$\{?[A-Za-z_]|<[^>]+>|os\.(?:getenv|environ))",
    re.I,
)

_HIGH_CONFIDENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pem_private_key",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
            re.M,
        ),
    ),
    ("openai_api_key", re.compile(r"\bsk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
)

_BEARER_RE = re.compile(r"(\bBearer\s+)([A-Za-z0-9._~+/=-]{16,})")

_ASSIGNMENT_RE = re.compile(
    r"(\b(?:[A-Z0-9_]*?(?:API_KEY|SECRET_KEY|ACCESS_KEY|AUTH_TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|"
    r"PRIVATE_KEY|CLIENT_SECRET|DB_PASSWORD|DATABASE_PASSWORD|POSTGRES_PASSWORD|MYSQL_PASSWORD|"
    r"REDIS_PASSWORD|PASSWORD|PASSWD|SECRET))\s*[:=]\s*['\"]?)([^\s'\"`,;]{8,})(['\"]?)",
    re.I,
)


def _is_placeholder(value: str) -> bool:
    v = (value or "").strip()
    if not v or len(v) < 8:
        return True
    if _PLACEHOLDER_RE.search(v):
        return True
    # Pure repeated characters like "00000000" or "aaaaaaaa"
    if len(set(v)) <= 2:
        return True
    return False


def redact_secrets(text: str) -> tuple[str, list[str]]:
    """Redact high-confidence secrets from ``text``.

    Preserves normal emails, phone numbers, dates, prices, version numbers,
    file paths, and code identifiers. Returns ``(cleaned_text, matched_kinds)``.
    """
    if not text:
        return text, []

    cleaned = text
    matched: list[str] = []

    for kind, pattern in _HIGH_CONFIDENCE_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub(REDACTED_TOKEN, cleaned)
            matched.append(kind)

    def _sub_bearer(m: re.Match[str]) -> str:
        tok = m.group(2)
        if _is_placeholder(tok):
            return m.group(0)
        if "bearer_token" not in matched:
            matched.append("bearer_token")
        return f"{m.group(1)}{REDACTED_TOKEN}"

    cleaned = _BEARER_RE.sub(_sub_bearer, cleaned)

    def _sub_assign(m: re.Match[str]) -> str:
        val = m.group(2)
        # Skip URLs without credentials or env var references or obvious placeholders
        if _is_placeholder(val) or val.startswith(("http://", "https://", "/", "./", "../")):
            return m.group(0)
        if "secret_assignment" not in matched:
            matched.append("secret_assignment")
        return f"{m.group(1)}{REDACTED_TOKEN}{m.group(3)}"

    cleaned = _ASSIGNMENT_RE.sub(_sub_assign, cleaned)
    return cleaned, matched
