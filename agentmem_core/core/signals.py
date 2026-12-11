"""C2: Signal-triggered memory extraction (fail-to-pass, user corrections, drift) + G4 write cost cap."""
from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentmem_core.core.code_anchors import (
    CodeAnchor,
    extract_symbol_source,
    normalize_rel_path,
    safe_resolve_under_root,
)
from agentmem_core.core.profiles import MemoryProfile, load_profile
from agentmem_core.core.scopes import normalize_override_key, resolve_write_scope
from agentmem_core.redact import redact_secrets

EventType = Literal["tool_result", "user_message", "assistant_message", "file_edit", "git_commit", "test_result"]

_ERROR_LINE_RE = re.compile(
    r"(?:Error|Exception|Traceback|FAILED|ModuleNotFoundError|ImportError|AttributeError|"
    r"TypeError|SyntaxError|PermissionError|ConnectionRefusedError|OperationalError|"
    r"AssertionError|ENOENT|EACCES|ERR_|exit\s+code\s+[1-9]|报错|失败|异常)",
    re.I,
)
_USER_CORRECTION_RE = re.compile(
    r"(?:^\s*(?:no|nope|actually|wait|stop|wrong)\b[,:\s]+|"
    r"\b(?:don't\s+(?:use|run|commit|edit|do|call)|do\s+not\s+(?:use|run|commit|edit|do|call)|"
    r"never\s+(?:use|run|commit|push|modify|edit|do|call|hardcode)|stop\s+using|"
    r"use\s+.+\s+instead\s+of|always\s+(?:use|run|check|keep|set|prefer|enable|disable)|"
    r"remember\s+to\s+(?:always\s+)?|please\s+always|we\s+switched\s+to)\b|"
    r"不对|错了|不要用|别用|不要提交|改用|以后都|记住要|必须用|统一用)",
    re.I,
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_PY_TRACE_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+\d+,\s+in\s+([A-Za-z_]\w*)')
_PYTEST_NODE_RE = re.compile(r"\b([A-Za-z0-9_./-]+\.py)::([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)")
_JS_TRACE_RE = re.compile(r"\bat\s+(?:async\s+)?([A-Za-z_$][\w$.]*)\s+\(([^():\n]+):\d+:\d+\)")
_GO_TRACE_RE = re.compile(r"\b(?:\(\*?([A-Za-z_]\w*)\)\.|([A-Za-z_]\w*)\.)([A-Za-z_]\w*)\(")
_RUST_TRACE_RE = re.compile(r"\b([A-Za-z_]\w*::[A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\b")
_SKIP_TRACE_SYMS = frozenset({"<module>", "<listcomp>", "<dictcomp>", "<genexpr>", "Object", "Module", "anonymous"})


def extract_traceback_symbols(text: str) -> list[tuple[str, str]]:
    """Extract ``(file_path_or_empty, symbol_name)`` pairs from Python/pytest/JS/TS/Go/Rust tracebacks."""
    if not text:
        return []
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(fpath: str, sym: str) -> None:
        s = sym.strip()
        if not s or s in _SKIP_TRACE_SYMS or s.startswith("<"):
            return
        norm_f = ""
        if fpath.strip():
            try:
                norm_f = normalize_rel_path(fpath.strip())
            except ValueError:
                norm_f = ""
        key = (norm_f, s)
        if key not in seen:
            seen.add(key)
            out.append(key)

    for m in _PY_TRACE_RE.finditer(text):
        _add(m.group(1), m.group(2))
    for m in _PYTEST_NODE_RE.finditer(text):
        sym = m.group(2).replace("::", ".")
        _add(m.group(1), sym)
    for m in _JS_TRACE_RE.finditer(text):
        _add(m.group(2), m.group(1))
    for m in _GO_TRACE_RE.finditer(text):
        recv = m.group(1) or m.group(2)
        fn = m.group(3)
        if recv and fn and not recv.islower():
            _add("", f"{recv}.{fn}")
        elif fn:
            _add("", fn)
    for m in _RUST_TRACE_RE.finditer(text):
        parts = m.group(1).split("::")
        if len(parts) >= 2:
            _add("", "::".join(parts[-2:]))
    return out


@dataclass(frozen=True)
class AgentEvent:
    """Normalized agent runtime event consumed by the C2 signal extraction pipeline."""

    event_type: EventType
    text: str = ""
    tool_name: str = ""
    command: str = ""
    exit_code: int | None = None
    error_signature: str = ""
    file_paths: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()
    override_key: str = ""
    timestamp: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def coerce(cls, raw: "AgentEvent | dict[str, Any]") -> "AgentEvent":
        if isinstance(raw, AgentEvent):
            return raw
        files = raw.get("file_paths") or raw.get("files") or ()
        if isinstance(files, str):
            files = (files,)
        syms = raw.get("symbols") or ()
        if isinstance(syms, str):
            syms = (syms,)
        safe_files: list[str] = []
        for p in files:
            if not str(p).strip():
                continue
            try:
                safe_files.append(normalize_rel_path(p))
            except ValueError:
                continue
        return cls(
            event_type=raw.get("event_type", "tool_result"),
            text=str(raw.get("text") or ""),
            tool_name=str(raw.get("tool_name") or ""),
            command=str(raw.get("command") or ""),
            exit_code=raw.get("exit_code"),
            error_signature=str(raw.get("error_signature") or ""),
            file_paths=tuple(safe_files),
            symbols=tuple(str(s).strip() for s in syms if str(s).strip()),
            override_key=str(raw.get("override_key") or ""),
            timestamp=raw.get("timestamp"),
            metadata=dict(raw.get("metadata") or {}),
        )


def _extract_error_signature(event: AgentEvent) -> str:
    if event.error_signature.strip():
        return event.error_signature.strip()[:160]
    for line in (event.text or "").splitlines():
        clean = line.strip()
        if clean and _ERROR_LINE_RE.search(clean):
            return clean[:160]
    if event.exit_code not in (None, 0):
        cmd = event.command or event.tool_name or "command"
        return f"{cmd} exited with code {event.exit_code}"[:160]
    return ""


def _command_family(command: str, tool_name: str) -> str:
    tokens = (command or "").strip().split()
    if not tokens:
        return (tool_name or "tool").casefold()
    # Skip env assignments like FOO=1 or runners like uv run / npx / poetry run
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        idx += 1
    if idx < len(tokens) and tokens[idx] in {"uv", "poetry", "npx", "python", "python3"}:
        if idx + 1 < len(tokens) and tokens[idx + 1] in {"run", "-m"} and idx + 2 < len(tokens):
            return tokens[idx + 2].casefold()
    return tokens[min(idx, len(tokens) - 1)].casefold()


def _slug(text: str, *, max_len: int = 42) -> str:
    raw = (text or "").strip()
    s = _SLUG_RE.sub("_", raw.casefold()).strip("_")
    has_non_ascii = any(ord(ch) > 127 for ch in raw)
    if not s:
        if not raw:
            return "signal"
        digest = hashlib.sha256(raw.casefold().encode("utf-8")).hexdigest()[:12]
        return f"u_{digest}"
    if has_non_ascii:
        digest = hashlib.sha256(raw.casefold().encode("utf-8")).hexdigest()[:8]
        prefix = s[: max(1, max_len - 9)].strip("_")
        return f"{prefix}_{digest}" if prefix else f"u_{digest}"
    return (s[:max_len].strip("_")) or "signal"


class WriteCostLimiter:
    """G4 write-cost upper bound enforcing bounded writes/window and near-duplicate suppression.

    Persists sliding-window state into SQLite ``runtime_state`` when ``store`` is attached
    so short-lived subprocess hooks (Claude Code / Codex) share one tamper-proof rate limit.
    """

    _NS = "g4_write_limiter"

    def __init__(self, *, max_writes_per_window: int = 32, window_seconds: float = 3600.0, store=None):
        self.max_writes_per_window = max(1, int(max_writes_per_window))
        self.window_seconds = max(1.0, float(window_seconds))
        self._store = store
        self._buckets: dict[tuple[str, str, str], deque[float]] = {}
        self._seen_hashes: dict[tuple[str, str, str], set[str]] = {}

    def _has_persistent_store(self) -> bool:
        return self._store is not None and hasattr(self._store, "get_runtime_state") and hasattr(self._store, "set_runtime_state")

    def _load_bucket(self, user_id: str, agent_id: str, scope_key: str, *, now: float, win: float) -> tuple[list[float], list[str]]:
        cutoff = now - win
        if self._has_persistent_store():
            data = self._store.get_runtime_state(
                self._NS,
                "window",
                user_id=user_id,
                agent_id=agent_id,
                scope_key=scope_key,
                now=now,
            ) or {}
            entries = [
                (float(item["ts"]), str(item["fp"]))
                for item in (data.get("entries") or ())
                if isinstance(item, dict) and float(item.get("ts", 0.0)) >= cutoff
            ]
            return [ts for ts, _ in entries], [fp for _, fp in entries]
        key = (user_id, agent_id, scope_key)
        bucket = self._buckets.setdefault(key, deque())
        seen = self._seen_hashes.setdefault(key, set())
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if not bucket:
            seen.clear()
        return list(bucket), list(seen)

    def inspect_usage(
        self,
        *,
        user_id: str,
        agent_id: str,
        scope_key: str,
        now: float,
        max_writes: int | None = None,
        window_seconds: float | None = None,
    ) -> dict[str, int]:
        """Read-only inspection of current sliding-window usage without mutating state."""
        limit = max(1, int(max_writes if max_writes is not None else self.max_writes_per_window))
        win = max(1.0, float(window_seconds if window_seconds is not None else self.window_seconds))
        cutoff = now - win
        if self._has_persistent_store():
            data = self._store.get_runtime_state(
                self._NS,
                "window",
                user_id=user_id,
                agent_id=agent_id,
                scope_key=scope_key,
                now=now,
            ) or {}
            used = sum(
                1
                for item in (data.get("entries") or ())
                if isinstance(item, dict) and float(item.get("ts", 0.0)) >= cutoff
            )
        else:
            bucket = self._buckets.get((user_id, agent_id, scope_key), ())
            used = sum(1 for ts in bucket if float(ts) >= cutoff)
        return {"used": int(used), "limit": int(limit), "window_seconds": int(win)}

    def allow(
        self,
        *,
        user_id: str,
        agent_id: str,
        scope_key: str,
        fingerprint: str,
        now: float,
        max_writes: int | None = None,
        window_seconds: float | None = None,
    ) -> tuple[bool, str, int]:
        limit = max(1, int(max_writes if max_writes is not None else self.max_writes_per_window))
        win = max(1.0, float(window_seconds if window_seconds is not None else self.window_seconds))
        timestamps, fps = self._load_bucket(user_id, agent_id, scope_key, now=now, win=win)
        if fingerprint in set(fps):
            return False, "duplicate_signal", len(timestamps)
        if len(timestamps) >= limit:
            return False, "write_budget_exceeded", len(timestamps)
        return True, "allowed", len(timestamps)

    def record(
        self,
        *,
        user_id: str,
        agent_id: str,
        scope_key: str,
        fingerprint: str,
        now: float,
        window_seconds: float | None = None,
    ) -> int:
        win = max(1.0, float(window_seconds if window_seconds is not None else self.window_seconds))
        if self._has_persistent_store():
            cutoff = now - win
            data = self._store.get_runtime_state(
                self._NS,
                "window",
                user_id=user_id,
                agent_id=agent_id,
                scope_key=scope_key,
                now=now,
            ) or {}
            entries = [
                {"ts": float(item["ts"]), "fp": str(item["fp"])}
                for item in (data.get("entries") or ())
                if isinstance(item, dict) and float(item.get("ts", 0.0)) >= cutoff
            ]
            entries.append({"ts": float(now), "fp": str(fingerprint)})
            self._store.set_runtime_state(
                self._NS,
                "window",
                {"entries": entries},
                user_id=user_id,
                agent_id=agent_id,
                scope_key=scope_key,
                expires_at=float(now) + win,
                now=now,
            )
            return len(entries)
        key = (user_id, agent_id, scope_key)
        bucket = self._buckets.setdefault(key, deque())
        seen = self._seen_hashes.setdefault(key, set())
        bucket.append(now)
        seen.add(fingerprint)
        return len(bucket)


class SignalExtractor:
    """Detects high-signal events (fail->pass, user corrections, code drift) and persists bounded memories.

    Persists pending failures and recent edits in ``runtime_state`` so multi-process CLI
    hooks (Claude Code / Codex) reliably detect cross-invocation ``fail -> pass`` transitions.
    """

    _NS_FAILURES = "c2_pending_failures"
    _NS_EDITS = "c2_recent_edits"
    _STATE_TTL = 1800.0

    def __init__(self, engine, *, max_pending_per_session: int = 32):
        self.engine = engine
        self.max_pending = max(4, int(max_pending_per_session))
        self._pending_failures: dict[tuple[str, str, str], deque[dict[str, Any]]] = {}
        self._recent_edits: dict[tuple[str, str, str], deque[dict[str, Any]]] = {}
        self.limiter = WriteCostLimiter(store=getattr(engine, "store", None))

    def _has_persistent_store(self) -> bool:
        st = getattr(self.engine, "store", None)
        return st is not None and hasattr(st, "get_runtime_state") and hasattr(st, "set_runtime_state")

    def _load_queue(self, namespace: str, user_id: str, agent_id: str, session_id: str, *, now: float) -> list[dict[str, Any]]:
        cutoff = now - self._STATE_TTL
        if self._has_persistent_store():
            data = self.engine.store.get_runtime_state(
                namespace,
                session_id,
                user_id=user_id,
                agent_id=agent_id,
                scope_key="session",
                now=now,
            ) or {}
            items = [
                item for item in (data.get("items") or ())
                if isinstance(item, dict) and float(item.get("timestamp", 0.0)) >= cutoff
            ]
            return items[-self.max_pending :]
        store_map = self._pending_failures if namespace == self._NS_FAILURES else self._recent_edits
        q = store_map.setdefault((user_id, agent_id, session_id), deque(maxlen=self.max_pending))
        return [item for item in q if float(item.get("timestamp", 0.0)) >= cutoff]

    def _save_queue(self, namespace: str, user_id: str, agent_id: str, session_id: str, items: list[dict[str, Any]], *, now: float) -> None:
        trimmed = items[-self.max_pending :]
        if self._has_persistent_store():
            self.engine.store.set_runtime_state(
                namespace,
                session_id,
                {"items": trimmed},
                user_id=user_id,
                agent_id=agent_id,
                scope_key="session",
                expires_at=float(now) + self._STATE_TTL,
                now=now,
            )
            return
        store_map = self._pending_failures if namespace == self._NS_FAILURES else self._recent_edits
        store_map[(user_id, agent_id, session_id)] = deque(trimmed, maxlen=self.max_pending)

    def process_event(
        self,
        event: AgentEvent | dict[str, Any],
        *,
        user_id: str = "default",
        agent_id: str = "default",
        session_id: str = "default",
        scope_key: str | None = None,
        repo_id: str | None = None,
        project_id: str | None = None,
        repo_root: str | Path | None = None,
        profile: str | Path | MemoryProfile | None = None,
    ) -> dict[str, Any]:
        ev = AgentEvent.coerce(event)
        spec = load_profile(profile) if profile is not None else self.engine.default_profile
        now = time.time() if ev.timestamp is None else float(ev.timestamp)
        eff_scope = resolve_write_scope(
            explicit_scope_key=scope_key,
            default_level=spec.default_write_scope_level,
            user_id=user_id,
            session_id=session_id,
            repo_id=repo_id,
            project_id=project_id,
        )
        do_redact = bool(getattr(self.engine, "redact_secrets", True))
        ev_text = redact_secrets(ev.text)[0] if (do_redact and ev.text) else ev.text
        ev_cmd = redact_secrets(ev.command)[0] if (do_redact and ev.command) else ev.command
        ev_err = redact_secrets(ev.error_signature)[0] if (do_redact and ev.error_signature) else ev.error_signature

        # 1. File edit / git commit -> record edit context & trigger C1 anchor staleness check
        if ev.event_type in ("file_edit", "git_commit"):
            edits = self._load_queue(self._NS_EDITS, user_id, agent_id, session_id, now=now)
            edits.append(
                {
                    "file_paths": list(ev.file_paths),
                    "symbols": list(ev.symbols),
                    "text": ev_text,
                    "timestamp": now,
                }
            )
            self._save_queue(self._NS_EDITS, user_id, agent_id, session_id, edits, now=now)
            drift_res = None
            if ev.file_paths or repo_root is not None:
                drift_res = self.engine.verify_anchors(
                    repo_root=repo_root,
                    changed_files=ev.file_paths,
                    user_id=user_id,
                    agent_id=agent_id,
                    timestamp=now,
                )
            return {
                "signal": "file_drift" if (drift_res and drift_res["stale_count"] > 0) else None,
                "written": False,
                "fact_id": None,
                "stale_check": drift_res,
                "writes_in_window": 0,
            }

        # 2. User explicit correction / constraint / durable preference
        if ev.event_type == "user_message":
            if not _USER_CORRECTION_RE.search(ev_text or ""):
                return {"signal": None, "written": False, "reason": "no_correction_signal", "fact_id": None}

            fp = hashlib.sha256(f"corr:{eff_scope}:{ev_text.strip().casefold()}".encode("utf-8")).hexdigest()[:20]
            ok, reason, count = self.limiter.allow(
                user_id=user_id,
                agent_id=agent_id,
                scope_key=eff_scope,
                fingerprint=fp,
                now=now,
                max_writes=spec.max_writes_per_window,
                window_seconds=spec.write_window_seconds,
            )
            if not ok:
                return {"signal": "user_correction", "written": False, "reason": reason, "writes_in_window": count, "fact_id": None}

            slug = _slug(ev.override_key or ev_text[:48])
            path = f"/corrections/{slug}.md"
            anchors = self._build_anchors(ev.file_paths, ev.symbols, repo_root=repo_root)
            rule_res = self.engine.ingest_rule(
                path,
                title=f"User Correction: {ev_text.strip()[:48]}",
                trigger_condition=f"When handling task related to {ev.override_key or slug.replace('_', ' ')}",
                action=ev_text.strip(),
                verification_result="Explicitly instructed/corrected by user",
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                scope_key=eff_scope,
                override_key=normalize_override_key(ev.override_key or slug),
                salience_tag="preference",
                always_active=False,
                anchors=anchors,
                repo_root=repo_root,
                timestamp=now,
            )
            new_count = self.limiter.record(
                user_id=user_id,
                agent_id=agent_id,
                scope_key=eff_scope,
                fingerprint=fp,
                now=now,
                window_seconds=spec.write_window_seconds,
            )
            return {
                "signal": "user_correction",
                "written": bool(rule_res.get("accepted")),
                "fact_id": rule_res.get("fact_id"),
                "path": rule_res.get("path"),
                "scope_key": eff_scope,
                "writes_in_window": new_count,
                **({"cross_agent_sharing": rule_res["cross_agent_sharing"]} if rule_res.get("cross_agent_sharing") else {}),
            }

        # 3. Tool / test result: fail -> pass detection
        if ev.event_type in ("tool_result", "test_result"):
            sanitized_ev = AgentEvent(
                event_type=ev.event_type,
                text=ev_text,
                tool_name=ev.tool_name,
                command=ev_cmd,
                exit_code=ev.exit_code,
                error_signature=ev_err,
                file_paths=ev.file_paths,
                symbols=ev.symbols,
                override_key=ev.override_key,
                timestamp=ev.timestamp,
                metadata=ev.metadata,
            )
            err_sig = _extract_error_signature(sanitized_ev)
            is_failure = (ev.exit_code is not None and ev.exit_code != 0) or (ev.exit_code is None and bool(err_sig))
            fam = _command_family(ev_cmd, ev.tool_name)
            pending = self._load_queue(self._NS_FAILURES, user_id, agent_id, session_id, now=now)

            if is_failure:
                trace_pairs = extract_traceback_symbols(ev_text)
                inferred_syms = [s for _, s in trace_pairs if s]
                inferred_files = [f for f, _ in trace_pairs if f]
                pending.append(
                    {
                        "family": fam,
                        "command": ev_cmd,
                        "tool_name": ev.tool_name,
                        "error_signature": err_sig or f"{fam} failed",
                        "text": ev_text[:500],
                        "file_paths": list(dict.fromkeys([*ev.file_paths, *inferred_files])),
                        "symbols": list(dict.fromkeys([*ev.symbols, *inferred_syms])),
                        "timestamp": now,
                    }
                )
                self._save_queue(self._NS_FAILURES, user_id, agent_id, session_id, pending, now=now)
                return {
                    "signal": "failure_buffered",
                    "written": False,
                    "pending_failures": len(pending),
                    "error_signature": err_sig,
                    "fact_id": None,
                }

            # Passing command: check if it resolves a buffered failure!
            is_success = ev.exit_code == 0 or (ev.exit_code is None and not err_sig)
            if not is_success or not pending:
                return {"signal": None, "written": False, "reason": "no_matching_failure", "fact_id": None}

            matched_idx: int | None = None
            ev_files = set(ev.file_paths)
            for idx in range(len(pending) - 1, -1, -1):
                cand = pending[idx]
                if now - float(cand["timestamp"]) > self._STATE_TTL:
                    continue
                same_family = cand["family"] == fam or (cand["tool_name"] and cand["tool_name"] == ev.tool_name)
                shared_files = bool(ev_files and set(cand["file_paths"]) & ev_files)
                if same_family or shared_files:
                    matched_idx = idx
                    break

            if matched_idx is None:
                return {"signal": None, "written": False, "reason": "unrelated_pass", "fact_id": None}

            failure = pending[matched_idx]
            del pending[matched_idx]
            self._save_queue(self._NS_FAILURES, user_id, agent_id, session_id, pending, now=now)

            # Gather files/edits touched between failure and passing verification
            recent_edits = self._load_queue(self._NS_EDITS, user_id, agent_id, session_id, now=now)
            edits = [
                e for e in recent_edits
                if float(failure["timestamp"]) <= float(e["timestamp"]) <= now
            ]
            all_files = list(dict.fromkeys([*failure["file_paths"], *(p for e in edits for p in e["file_paths"]), *ev.file_paths]))
            all_syms = list(dict.fromkeys([*failure["symbols"], *(s for e in edits for s in e["symbols"]), *ev.symbols]))
            edit_notes = "; ".join(str(e["text"]).strip() for e in edits if str(e["text"]).strip())
            fix_parts = []
            if ev_cmd and ev_cmd != failure["command"]:
                fix_parts.append(f"Run `{ev_cmd}` instead of `{failure['command']}`")
            if edit_notes:
                fix_parts.append(edit_notes)
            if ev_text.strip() and not fix_parts:
                fix_parts.append(ev_text.strip()[:240])
            action_text = "; ".join(fix_parts) or f"Apply verified fix and run `{ev_cmd or fam}`"

            fp_src = f"f2p:{eff_scope}:{failure['error_signature'].casefold()}:{action_text.casefold()}"
            fp = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()[:20]
            ok, reason, count = self.limiter.allow(
                user_id=user_id,
                agent_id=agent_id,
                scope_key=eff_scope,
                fingerprint=fp,
                now=now,
                max_writes=spec.max_writes_per_window,
                window_seconds=spec.write_window_seconds,
            )
            if not ok:
                return {"signal": "fail_to_pass", "written": False, "reason": reason, "writes_in_window": count, "fact_id": None}

            rule_slug = _slug(f"{fam}_{failure['error_signature'][:36]}")
            path = f"/learned/{rule_slug}.md"
            anchors = self._build_anchors(all_files, all_syms, repo_root=repo_root)
            rule_res = self.engine.ingest_rule(
                path,
                title=f"Fix {fam}: {failure['error_signature'][:42]}",
                trigger_condition=f"When `{failure['command'] or fam}` fails with: {failure['error_signature']}",
                action=action_text,
                verification_result=f"Verified passing (`exit_code=0`) via `{ev_cmd or ev.tool_name}`",
                notes=f"Files: {', '.join(all_files)}" if all_files else "",
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                scope_key=eff_scope,
                override_key=normalize_override_key(ev.override_key or rule_slug),
                salience_tag="core_rule",
                always_active=False,
                anchors=anchors,
                repo_root=repo_root,
                timestamp=now,
            )
            new_count = self.limiter.record(
                user_id=user_id,
                agent_id=agent_id,
                scope_key=eff_scope,
                fingerprint=fp,
                now=now,
                window_seconds=spec.write_window_seconds,
            )
            return {
                "signal": "fail_to_pass",
                "written": bool(rule_res.get("accepted")),
                "fact_id": rule_res.get("fact_id"),
                "path": rule_res.get("path"),
                "scope_key": eff_scope,
                "anchors": rule_res.get("anchors", []),
                "writes_in_window": new_count,
                **({"cross_agent_sharing": rule_res["cross_agent_sharing"]} if rule_res.get("cross_agent_sharing") else {}),
            }

        return {"signal": None, "written": False, "reason": "ignored_event_type", "fact_id": None}

    @staticmethod
    def _build_anchors(
        files: list[str] | tuple[str, ...],
        symbols: list[str] | tuple[str, ...],
        *,
        repo_root: str | Path | None = None,
    ) -> list[CodeAnchor]:
        anchors: list[CodeAnchor] = []
        norm_files: list[str] = []
        for f in files:
            if not str(f).strip():
                continue
            try:
                nf = normalize_rel_path(f)
            except ValueError:
                continue
            if nf and nf not in norm_files:
                norm_files.append(nf)
        norm_syms = list(dict.fromkeys(str(s).strip() for s in symbols if str(s).strip()))

        if not norm_files:
            return anchors

        # When repo_root is known, ignore phantom/external paths that don't exist in this repo
        # (e.g. venv site-packages or test paths from logs) so they don't trigger immediate false staleness.
        existing_texts: dict[str, tuple[str, str]] = {}
        if repo_root is not None:
            for nf in norm_files:
                try:
                    full = safe_resolve_under_root(repo_root, nf)
                except ValueError:
                    continue
                if full.is_file():
                    existing_texts[nf] = (full.read_text(encoding="utf-8", errors="replace"), full.suffix)
            if existing_texts:
                norm_files = [f for f in norm_files if f in existing_texts]

        if not norm_syms:
            return [CodeAnchor(file_path=f, anchor_type="file") for f in norm_files]

        # When repo_root is available, bind each symbol to the exact file that defines it
        # so sibling-function or unrelated-file edits do NOT cause false staleness.
        symbol_bound_files: set[str] = set()
        seen_pairs: set[tuple[str, str]] = set()
        if existing_texts:
            for sym in norm_syms:
                for nf, (txt, suf) in existing_texts.items():
                    if extract_symbol_source(txt, sym, suffix=suf) is not None:
                        if (nf, sym) not in seen_pairs:
                            seen_pairs.add((nf, sym))
                            anchors.append(CodeAnchor(file_path=nf, anchor_type="symbol", symbol_name=sym))
                            symbol_bound_files.add(nf)
                        break

        if not anchors:
            # Fallback when repo_root was not supplied or symbol wasn't found on disk
            primary = norm_files[0]
            for sym in norm_syms:
                anchors.append(CodeAnchor(file_path=primary, anchor_type="symbol", symbol_name=sym))
            symbol_bound_files.add(primary)

        for f in norm_files:
            if f not in symbol_bound_files:
                anchors.append(CodeAnchor(file_path=f, anchor_type="file"))
        return anchors
