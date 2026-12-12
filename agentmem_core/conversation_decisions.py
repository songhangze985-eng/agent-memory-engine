"""Trusted host tool contracts for scoped reads and evidence-backed decisions."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, wait
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from threading import BoundedSemaphore, Thread
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class ToolScope:
    owner_id: str
    conversation_id: str
    agent_id: str


@dataclass(frozen=True)
class ScopedTool:
    run: Callable[[ToolScope, dict[str, Any]], Any]


class Decision(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    WAIT = "WAIT"


@dataclass(frozen=True)
class DecisionResult:
    decision: Decision
    reason_code: str


class ToolExecutionTimeout(TimeoutError):
    pass


class ToolExecutor:
    def __init__(self, timeout: float, capacity: int = 8):
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("tool timeout must be positive and finite")
        self.timeout = timeout
        self._slots = BoundedSemaphore(capacity)

    def run(self, callback, *args):
        if not self._slots.acquire(blocking=False):
            raise ToolExecutionTimeout("tool executor is at capacity")
        future = Future()

        def invoke():
            try:
                future.set_result(callback(*args))
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                self._slots.release()

        worker = Thread(target=invoke, name="workspace-tool", daemon=True)
        try:
            worker.start()
        except BaseException:
            self._slots.release()
            raise
        if not wait((future,), timeout=self.timeout).done:
            raise ToolExecutionTimeout("tool execution timed out")
        return future.result()


@dataclass(frozen=True)
class DecisionTool:
    """A read-only host classifier with its own exact source grammar and reason vocabulary."""

    memory_key: str
    extract: Callable[[str], str | None]
    run: Callable[[ToolScope, str], DecisionResult | None]
    reasons: Mapping[str, str]

    def __post_init__(self):
        if not isinstance(self.memory_key, str) or not self.memory_key.strip() or len(self.memory_key) > 128:
            raise ValueError("decision memory key must contain 1–128 characters")
        reasons = dict(self.reasons)
        for code, text in reasons.items():
            if (not isinstance(code, str) or not code.strip() or len(code) > 64
                    or code in {"NO_CONFIRMED_EVIDENCE", "NO_TOOL_EVIDENCE", "UNCONFIRMED_CHANGE"}
                    or not isinstance(text, str) or not text.strip() or len(text) > 256 or not text.isprintable()):
                raise ValueError("decision reasons require a code and a short display string")
        object.__setattr__(self, "reasons", MappingProxyType(reasons))

    def subject(self, text: str) -> str | None:
        value = self.extract(text)
        if value is not None and (
            not isinstance(value, str) or not value.strip() or len(value) > 128
            or any(not character.isprintable() for character in value)
        ):
            raise ValueError("decision extractor returned an invalid subject")
        return value

    def evaluate(self, scope: ToolScope, subject: str | None) -> dict:
        state = Decision.WAIT
        reason = "尚无已确认的决策对象。"
        reason_code = "NO_CONFIRMED_EVIDENCE"
        if subject is not None:
            result = self.run(scope, subject)
            reason = "工具未找到可用于决策的记录。"
            reason_code = "NO_TOOL_EVIDENCE"
            if result is not None:
                if not isinstance(result, DecisionResult) or not isinstance(result.decision, Decision):
                    raise ValueError("decision tool returned an invalid outcome")
                if not isinstance(result.reason_code, str) or result.reason_code not in self.reasons:
                    raise ValueError("decision tool returned an unknown reason code")
                state, reason_code = result.decision, result.reason_code
                reason = self.reasons[reason_code]
        return {"decision": state.value, "subject": subject, "reason_code": reason_code, "reason": reason}
