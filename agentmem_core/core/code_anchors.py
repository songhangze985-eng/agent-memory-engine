"""C1: Fact-level code anchors (file / symbol / line_range / git_commit / package_version) & staleness tracking."""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    import tomllib  # Python 3.11+ stdlib
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from agentmem_core.core.facts import UnifiedFactLedger
from agentmem_core.core.scopes import ScopeChain, normalize_scope_key
from agentmem_core.storage.raw_first import _agent_sql

ANCHOR_TYPES = ("file", "symbol", "line_range", "git_commit", "package_version")

_BRACE_SUFFIXES = frozenset({
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".go", ".rs", ".java", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs",
})
_GENERIC_SYMBOL_RE_TEMPLATE = r"(?:def|class|function|func|fn|const|let|var|type|interface|struct|enum|trait)\s+{name}\b"
_DEP_LINE_RE = re.compile(
    r"""['"]?([A-Za-z0-9_./@-]+)['"]?\s*(?:((?:==|>=|<=|~=|!=|>|<)[0-9A-Za-z._,*+-]+)|[:=]\s*['"]?([~^><=!*0-9A-Za-z._,+-]+)['"]?)"""
)
_GO_MOD_LINE_RE = re.compile(r"^\s*(?:require\s+)?([A-Za-z0-9_./-]+)\s+(v[0-9][^\s/]*)\b")
_LOCK_PKG_BLOCK_RE = re.compile(r"\[\[package\]\](.*?)(?=\n\[\[|\Z)", re.S)
_TOML_NAME_RE = re.compile(r'^\s*name\s*=\s*["\']([^"\']+)["\']', re.M)
_TOML_VER_RE = re.compile(r'^\s*version\s*=\s*["\']([^"\']+)["\']', re.M)
_CARGO_INLINE_VER_RE = re.compile(r'version\s*=\s*["\']([^"\']+)["\']')

# Optional pluggable tree-sitter extractor hook: (text, symbol_name, suffix) -> source_slice | None
_TREESITTER_EXTRACTOR: Callable[[str, str, str], str | None] | None = None


def set_treesitter_extractor(fn: Callable[[str, str, str], str | None] | None) -> None:
    """Register an optional external tree-sitter symbol extractor hook (zero hard dependency)."""
    global _TREESITTER_EXTRACTOR
    _TREESITTER_EXTRACTOR = fn


def normalize_rel_path(path: str | Path) -> str:
    """Normalize a repository-relative path into POSIX form without leading ./ or /.

    Rejects NUL bytes and parent-directory traversal segments (``..``).
    """
    raw = str(path or "").replace("\\", "/").strip()
    if "\x00" in raw:
        raise ValueError(f"invalid path containing NUL byte: {path!r}")
    while raw.startswith("./"):
        raw = raw[2:]
    cleaned = raw.lstrip("/")
    parts = [p for p in cleaned.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ValueError(f"path traversal rejected: {path!r}")
    return "/".join(parts)


def safe_resolve_under_root(repo_root: str | Path, rel_path: str | Path) -> Path:
    """Resolve ``rel_path`` strictly inside ``repo_root``, blocking ``..`` and symlink escapes."""
    rel = normalize_rel_path(rel_path)
    root_resolved = Path(repo_root).resolve()
    if not rel:
        return root_resolved
    candidate = (root_resolved / rel).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"path escapes repo_root: {rel_path!r}") from exc
    return candidate


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:24]


def _mask_brace_code(text: str, *, suffix: str = "", keep_strings: bool = False) -> str:
    """Mask comments (and optionally string contents) with spaces while preserving line breaks.

    Preserves exact character offsets and line numbers so brace depth tracking and
    declaration regexes never get confused by braces or keywords inside strings or comments.
    Handles ``//``, ``/* ... */``, ``"..."``, ``'...'`` (including Rust lifetimes ``'a``),
    JS/TS/Go backtick strings, and Rust raw strings ``r#"..."#``.
    """
    is_rust = suffix.casefold() == ".rs"
    is_backtick_lang = suffix.casefold() in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go"}
    n = len(text)
    out: list[str] = []
    i = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        # Line comment //
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Block comment /* ... */ (supports nested comments in Rust)
        if ch == "/" and nxt == "*":
            depth = 1
            out.append(" ")
            out.append(" ")
            i += 2
            while i < n and depth > 0:
                if is_rust and text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    out.append(" ")
                    out.append(" ")
                    i += 2
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            continue
        # Rust raw string r#"..."# or br#"..."#
        if is_rust and ch in ("r", "b") and (
            (ch == "r" and i + 1 < n and text[i + 1] in ('"', "#"))
            or (ch == "b" and i + 2 < n and text[i + 1] == "r" and text[i + 2] in ('"', "#"))
        ):
            start = i
            j = i + (2 if ch == "b" else 1)
            hashes = 0
            while j < n and text[j] == "#":
                hashes += 1
                j += 1
            if j < n and text[j] == '"':
                closing = '"' + ("#" * hashes)
                end_pos = text.find(closing, j + 1)
                stop = (end_pos + len(closing)) if end_pos != -1 else n
                seg = text[start:stop]
                if keep_strings:
                    out.append(seg)
                else:
                    out.extend("\n" if c == "\n" else " " for c in seg)
                i = stop
                continue
        # Double-quoted string
        if ch == '"':
            out.append('"' if keep_strings else " ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    if keep_strings:
                        out.append(c)
                        out.append(text[i + 1])
                    else:
                        out.append(" ")
                        out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"' if keep_strings else " ")
                    i += 1
                    break
                out.append(c if keep_strings else ("\n" if c == "\n" else " "))
                i += 1
            continue
        # Backtick template / raw string (JS/TS/Go)
        if ch == "`" and is_backtick_lang:
            out.append("`" if keep_strings else " ")
            i += 1
            while i < n:
                c = text[i]
                if suffix.casefold() != ".go" and c == "\\" and i + 1 < n:
                    if keep_strings:
                        out.append(c)
                        out.append(text[i + 1])
                    else:
                        out.append(" ")
                        out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == "`":
                    out.append("`" if keep_strings else " ")
                    i += 1
                    break
                out.append(c if keep_strings else ("\n" if c == "\n" else " "))
                i += 1
            continue
        # Single-quoted string/char (skip Rust lifetimes like 'a / 'static)
        if ch == "'":
            if is_rust:
                # Rust char literal: 'x', '\n', '\x7f', '\u{1234}'
                char_m = re.match(r"'(?:\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\n])'", text[i : i + 16])
                if not char_m:
                    out.append(ch)
                    i += 1
                    continue
                seg = char_m.group(0)
                out.append(seg if keep_strings else (" " * len(seg)))
                i += len(seg)
                continue
            out.append("'" if keep_strings else " ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    if keep_strings:
                        out.append(c)
                        out.append(text[i + 1])
                    else:
                        out.append(" ")
                        out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c == "'":
                    out.append("'" if keep_strings else " ")
                    i += 1
                    break
                out.append(c if keep_strings else ("\n" if c == "\n" else " "))
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_brace(masked: str, open_pos: int) -> int:
    """Return index of matching ``}`` for ``{`` at ``open_pos`` in masked source, or -1."""
    depth = 0
    for idx in range(open_pos, len(masked)):
        ch = masked[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _offset_to_line(text: str, pos: int) -> int:
    return text.count("\n", 0, max(0, pos)) + 1


def _brace_decl_patterns(suffix: str) -> list[tuple[str, re.Pattern[str]]]:
    suf = suffix.casefold()
    if suf == ".go":
        return [
            ("method", re.compile(r"^\s*func\s*\(\s*\w+\s+\*?([A-Za-z_]\w*)\s*\)\s*([A-Za-z_]\w*)\s*\(", re.M)),
            ("function", re.compile(r"^\s*func\s+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*\(", re.M)),
            ("type", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b", re.M)),
        ]
    if suf == ".rs":
        return [
            ("impl", re.compile(r"^\s*(?:unsafe\s+)?impl(?:<[^>]*>)?\s+(?:[A-Za-z_][\w:<>]*\s+for\s+)?([A-Za-z_]\w*)\b", re.M)),
            ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(", re.M)),
            ("type", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z_]\w*)\b", re.M)),
        ]
    if suf in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}:
        return [
            ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)\b", re.M)),
            ("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\(", re.M)),
            ("arrow", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:<[^>]*>\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>", re.M)),
            ("interface", re.compile(r"^\s*(?:export\s+)?(?:interface|enum)\s+([A-Za-z_$][\w$]*)\b", re.M)),
            ("type", re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*=", re.M)),
        ]
    # Java / C# / C++ / C fallback
    return [
        ("class", re.compile(r"^\s*(?:public|private|protected|internal|abstract|final|static|\s)*(?:class|interface|struct|enum)\s+([A-Za-z_]\w*)\b", re.M)),
        ("function", re.compile(r"^\s*(?:public|private|protected|static|async|virtual|override|inline|extern|\s)*[A-Za-z_][\w<>,\s*&:\[\]]*\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?\{", re.M)),
    ]


_TS_METHOD_RE = re.compile(
    r"^\s*(?:public|private|protected|static|readonly|override|abstract|async|get|set|\s)*"
    r"([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\([^;{}]*\)\s*(?::[^{;]+)?\{",
    re.M,
)
_TS_NON_METHOD_KEYWORDS = frozenset({"if", "for", "while", "switch", "catch", "constructor", "return", "else", "try", "do"})
_RUST_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(",
    re.M,
)


def list_symbols_in_source(text: str, *, suffix: str = "") -> list[dict[str, Any]]:
    """List top-level and class/impl member symbols with exact 1-based line ranges.

    Supports Python via ``ast`` and TS/JS/Go/Rust/Java/C++ via a zero-dependency
    string/comment-aware brace-scope parser.
    """
    if not text:
        return []
    suf = suffix.casefold()
    symbols: list[dict[str, Any]] = []

    if suf == ".py" or (not suf and ("def " in text or "class " in text)):
        try:
            tree = ast.parse(text)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    end = getattr(node, "end_lineno", node.lineno)
                    symbols.append({
                        "name": node.name,
                        "qualified_name": node.name,
                        "kind": "function",
                        "line_start": node.lineno,
                        "line_end": end,
                    })
                elif isinstance(node, ast.ClassDef):
                    end = getattr(node, "end_lineno", node.lineno)
                    symbols.append({
                        "name": node.name,
                        "qualified_name": node.name,
                        "kind": "class",
                        "line_start": node.lineno,
                        "line_end": end,
                    })
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            cend = getattr(child, "end_lineno", child.lineno)
                            symbols.append({
                                "name": child.name,
                                "qualified_name": f"{node.name}.{child.name}",
                                "kind": "method",
                                "line_start": child.lineno,
                                "line_end": cend,
                            })
            if suf == ".py" or symbols:
                return symbols
        except SyntaxError:
            if suf == ".py":
                return []

    if suf in _BRACE_SUFFIXES or not suf:
        masked = _mask_brace_code(text, suffix=suf, keep_strings=False)
        n = len(masked)
        # Precompute top-level brace depth at line starts so nested local functions don't shadow top-level symbols
        line_depths: dict[int, int] = {}
        depth = 0
        line_start_pos = 0
        line_depths[0] = 0
        for idx, ch in enumerate(masked):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif ch == "\n":
                line_start_pos = idx + 1
                line_depths[line_start_pos] = depth

        seen_spans: set[tuple[str, int]] = set()
        for kind, pat in _brace_decl_patterns(suf):
            for m in pat.finditer(masked):
                line_pos = masked.rfind("\n", 0, m.start()) + 1
                if line_depths.get(line_pos, 0) != 0:
                    continue
                if kind == "method" and suf == ".go":
                    recv, mname = m.group(1), m.group(2)
                    name = mname
                    qname = f"{recv}.{mname}"
                else:
                    name = m.group(1)
                    qname = name

                # Find body opening brace or statement terminator (e.g. single-line TS type / arrow)
                brace_pos = masked.find("{", m.end() - 1)
                semi_pos = masked.find(";", m.end())
                nl_pos = masked.find("\n", m.end())
                if kind in ("type", "arrow") and (brace_pos == -1 or (semi_pos != -1 and semi_pos < brace_pos)):
                    end_pos = semi_pos if semi_pos != -1 else (nl_pos if nl_pos != -1 else n - 1)
                elif brace_pos != -1:
                    end_pos = _find_matching_brace(masked, brace_pos)
                    if end_pos == -1:
                        end_pos = min(n - 1, brace_pos + 1)
                else:
                    end_pos = nl_pos if nl_pos != -1 else n - 1

                l_start = _offset_to_line(text, m.start())
                l_end = _offset_to_line(text, end_pos)
                key = (qname, l_start)
                if key not in seen_spans:
                    seen_spans.add(key)
                    symbols.append({
                        "name": name,
                        "qualified_name": qname,
                        "kind": kind,
                        "line_start": l_start,
                        "line_end": l_end,
                    })

                # Parse member methods inside TS/JS class or Rust impl blocks
                if kind == "class" and brace_pos != -1 and end_pos > brace_pos and suf in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}:
                    body_masked = masked[brace_pos + 1 : end_pos]
                    # Track depth inside class body (only capture depth-0 methods)
                    b_depth = 0
                    b_line_depths = {0: 0}
                    for b_i, b_c in enumerate(body_masked):
                        if b_c == "{":
                            b_depth += 1
                        elif b_c == "}":
                            b_depth = max(0, b_depth - 1)
                        elif b_c == "\n":
                            b_line_depths[b_i + 1] = b_depth
                    for mm in _TS_METHOD_RE.finditer(body_masked):
                        mname = mm.group(1)
                        if mname in _TS_NON_METHOD_KEYWORDS:
                            continue
                        ml_pos = body_masked.rfind("\n", 0, mm.start()) + 1
                        if b_line_depths.get(ml_pos, 0) != 0:
                            continue
                        m_open = brace_pos + 1 + mm.end() - 1
                        m_close = _find_matching_brace(masked, m_open)
                        if m_close == -1:
                            continue
                        ml_start = _offset_to_line(text, brace_pos + 1 + mm.start())
                        ml_end = _offset_to_line(text, m_close)
                        mq = f"{name}.{mname}"
                        if (mq, ml_start) not in seen_spans:
                            seen_spans.add((mq, ml_start))
                            symbols.append({
                                "name": mname,
                                "qualified_name": mq,
                                "kind": "method",
                                "line_start": ml_start,
                                "line_end": ml_end,
                            })
                elif kind == "impl" and brace_pos != -1 and end_pos > brace_pos and suf == ".rs":
                    body_masked = masked[brace_pos + 1 : end_pos]
                    for rm in _RUST_FN_RE.finditer(body_masked):
                        mname = rm.group(1)
                        abs_start = brace_pos + 1 + rm.start()
                        m_open = masked.find("{", brace_pos + 1 + rm.end())
                        if m_open == -1 or m_open >= end_pos:
                            continue
                        m_close = _find_matching_brace(masked, m_open)
                        if m_close == -1:
                            continue
                        ml_start = _offset_to_line(text, abs_start)
                        ml_end = _offset_to_line(text, m_close)
                        mq = f"{name}::{mname}"
                        if (mq, ml_start) not in seen_spans:
                            seen_spans.add((mq, ml_start))
                            symbols.append({
                                "name": mname,
                                "qualified_name": mq,
                                "kind": "method",
                                "line_start": ml_start,
                                "line_end": ml_end,
                            })

    symbols.sort(key=lambda s: (s["line_start"], -(s["line_end"] - s["line_start"])))
    return symbols


def find_enclosing_symbols(
    text: str,
    changed_lines: list[int] | tuple[int, ...] | set[int],
    *,
    suffix: str = "",
) -> list[str]:
    """Return the most specific enclosing symbol names covering any of ``changed_lines``."""
    if not text or not changed_lines:
        return []
    syms = list_symbols_in_source(text, suffix=suffix)
    if not syms:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for line_no in sorted(int(x) for x in changed_lines if int(x) > 0):
        # Pick the innermost (smallest span) enclosing symbol for each touched line
        enclosing = [s for s in syms if s["line_start"] <= line_no <= s["line_end"]]
        if not enclosing:
            continue
        enclosing.sort(key=lambda s: (s["line_end"] - s["line_start"], 0 if s["kind"] in ("method", "function", "arrow") else 1))
        chosen = enclosing[0]["qualified_name"]
        if chosen not in seen:
            seen.add(chosen)
            found.append(chosen)
    return found


def extract_symbol_source(text: str, symbol_name: str, *, suffix: str = "") -> str | None:
    """Extract canonical source slice for a Python AST symbol, brace-scoped symbol, or optional tree-sitter hook."""
    if not symbol_name or not text:
        return None
    target = symbol_name.strip()

    # Optional pluggable tree-sitter hook takes priority if user registered one
    if _TREESITTER_EXTRACTOR is not None:
        try:
            ts_src = _TREESITTER_EXTRACTOR(text, target, suffix)
            if ts_src is not None:
                return ts_src
        except Exception:
            pass

    lines = text.splitlines()
    syms = list_symbols_in_source(text, suffix=suffix)
    # Normalize Class::method vs Class.method for cross-syntax lookup
    norm_alt = target.replace("::", ".") if "::" in target else target.replace(".", "::")
    # 1. Exact qualified_name match
    for s in syms:
        if s["qualified_name"] in (target, norm_alt):
            return "\n".join(lines[s["line_start"] - 1 : s["line_end"]])
    # 2. Exact unqualified name match (prefer function/method/class/type over impl)
    for s in syms:
        if s["name"] == target and s["kind"] != "impl":
            return "\n".join(lines[s["line_start"] - 1 : s["line_end"]])
    for s in syms:
        if s["name"] == target:
            return "\n".join(lines[s["line_start"] - 1 : s["line_end"]])

    # If the file is a known AST/brace language, do NOT fall back to blind 25-line regex
    if suffix.casefold() in ({".py"} | _BRACE_SUFFIXES):
        return None

    # Generic fallback for unknown languages
    pat = re.compile(_GENERIC_SYMBOL_RE_TEMPLATE.format(name=re.escape(target)))
    for idx, line in enumerate(lines):
        if pat.search(line):
            return "\n".join(lines[idx : min(len(lines), idx + 25)])
    return None


def _hash_symbol_source(sym_src: str, *, suffix: str = "") -> str:
    """Compute a comment- and formatting-tolerant hash of an extracted symbol body.

    Editing comments or blank lines inside/around a symbol does not cause false staleness,
    while any actual AST/code/literal modification immediately changes the hash.
    """
    suf = suffix.casefold()
    if suf == ".py":
        try:
            tree = ast.parse(sym_src)
            return _sha256_text(ast.unparse(tree))
        except SyntaxError:
            pass
    if suf in _BRACE_SUFFIXES:
        no_comments = _mask_brace_code(sym_src, suffix=suf, keep_strings=True)
        normalized = "\n".join(
            re.sub(r"\s+", " ", ln).strip()
            for ln in no_comments.splitlines()
            if ln.strip()
        )
        return _sha256_text(normalized)
    return _sha256_text(sym_src)


def get_git_head(repo_root: str | Path) -> str:
    """Return current git HEAD commit SHA for ``repo_root``, or empty string if not a git repo."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(Path(repo_root).resolve()), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def git_file_changed_since(repo_root: str | Path, commit_sha: str, file_path: str = "") -> bool | None:
    """Return True if ``file_path`` (or HEAD when empty) drifted from ``commit_sha`` in git."""
    if not commit_sha:
        return None
    root = str(Path(repo_root).resolve())
    head = get_git_head(root)
    if not head:
        return None
    if not file_path:
        return not (head.startswith(commit_sha) or commit_sha.startswith(head))
    try:
        # Compare commit_sha against current working tree for file_path
        proc = subprocess.run(
            ["git", "-C", root, "diff", "--name-only", commit_sha, "--", file_path],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0:
            # Unknown/unreachable commit SHA -> treat as drifted if HEAD differs
            return not (head.startswith(commit_sha) or commit_sha.startswith(head))
        return bool(proc.stdout.strip())
    except Exception:
        return None


def _extract_toml_pkg_version(text: str, target: str, *, file_name: str) -> str | None:
    # Lockfiles: uv.lock, poetry.lock, Cargo.lock use [[package]] blocks
    if file_name in {"uv.lock", "poetry.lock", "cargo.lock"}:
        if tomllib is not None:
            try:
                data = tomllib.loads(text)
                for pkg in data.get("package") or ():
                    if isinstance(pkg, dict) and str(pkg.get("name") or "").strip().casefold() == target:
                        ver = str(pkg.get("version") or "").strip()
                        if ver:
                            return ver
            except Exception:
                pass
        for block in _LOCK_PKG_BLOCK_RE.findall(text):
            nm = _TOML_NAME_RE.search(block)
            vm = _TOML_VER_RE.search(block)
            if nm and vm and nm.group(1).strip().casefold() == target:
                return vm.group(1).strip()
        return None

    # Cargo.toml
    if file_name == "cargo.toml":
        if tomllib is not None:
            try:
                data = tomllib.loads(text)
                for sec in ("dependencies", "dev-dependencies", "build-dependencies"):
                    deps = data.get(sec)
                    if isinstance(deps, dict):
                        for k, v in deps.items():
                            if str(k).casefold() == target:
                                if isinstance(v, str):
                                    return v.strip()
                                if isinstance(v, dict) and v.get("version"):
                                    return str(v["version"]).strip()
            except Exception:
                pass
        for line in text.splitlines():
            clean = line.split("#", 1)[0].strip()
            if not clean:
                continue
            m = re.match(r'^([A-Za-z0-9_.-]+)\s*=\s*(.+)$', clean)
            if m and m.group(1).casefold() == target:
                rhs = m.group(2).strip()
                if rhs.startswith(("\"", "'")):
                    return rhs.strip("\"' ")
                vm = _CARGO_INLINE_VER_RE.search(rhs)
                if vm:
                    return vm.group(1).strip()
        return None

    # pyproject.toml
    if file_name == "pyproject.toml" and tomllib is not None:
        try:
            data = tomllib.loads(text)
            dep_lists: list[str] = []
            proj = data.get("project") or {}
            if isinstance(proj.get("dependencies"), list):
                dep_lists.extend(str(x) for x in proj["dependencies"])
            opt = proj.get("optional-dependencies") or {}
            if isinstance(opt, dict):
                for vals in opt.values():
                    if isinstance(vals, list):
                        dep_lists.extend(str(x) for x in vals)
            groups = data.get("dependency-groups") or {}
            if isinstance(groups, dict):
                for vals in groups.values():
                    if isinstance(vals, list):
                        dep_lists.extend(str(x) for x in vals if isinstance(x, str))
            for spec in dep_lists:
                m = re.match(r"^\s*([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?\s*((?:==|>=|<=|~=|!=|>|<)[^;\s]+)", spec)
                if m and m.group(1).casefold() == target:
                    return m.group(2).strip()
            poetry = ((data.get("tool") or {}).get("poetry") or {})
            for sec in ("dependencies", "dev-dependencies"):
                pdeps = poetry.get(sec)
                if isinstance(pdeps, dict):
                    for k, v in pdeps.items():
                        if str(k).casefold() == target:
                            if isinstance(v, str):
                                return v.strip()
                            if isinstance(v, dict) and v.get("version"):
                                return str(v["version"]).strip()
        except Exception:
            pass
    return None


def extract_package_version(text: str, package_name: str, *, file_path: str = "") -> str | None:
    """Extract declared/locked version spec for ``package_name`` across major manifests & lockfiles.

    Supports ``package.json``, ``package-lock.json``, ``pyproject.toml``, ``uv.lock``,
    ``poetry.lock``, ``requirements.txt``, ``go.mod``, ``Cargo.toml``, and ``Cargo.lock``.
    """
    if not package_name or not text:
        return None
    target = package_name.strip().casefold()
    fname = Path(file_path).name.casefold() if file_path else ""

    if fname == "package-lock.json" or file_path.endswith(".json"):
        try:
            data = json.loads(text)
            if fname == "package-lock.json" or "packages" in data:
                pkgs = data.get("packages")
                if isinstance(pkgs, dict):
                    for k, meta in pkgs.items():
                        if not isinstance(meta, dict):
                            continue
                        norm_k = str(k).casefold()
                        if norm_k == f"node_modules/{target}" or norm_k.endswith(f"/node_modules/{target}"):
                            ver = str(meta.get("version") or "").strip()
                            if ver:
                                return ver
            for section in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
                deps = data.get(section)
                if isinstance(deps, dict):
                    for k, v in deps.items():
                        if str(k).casefold() == target:
                            if isinstance(v, dict) and v.get("version"):
                                return str(v["version"]).strip()
                            if isinstance(v, str):
                                return v.strip()
        except Exception:
            pass

    if fname == "go.mod":
        for line in text.splitlines():
            clean = line.split("//", 1)[0].strip()
            if not clean:
                continue
            m = _GO_MOD_LINE_RE.match(clean)
            if m:
                mod_path = m.group(1).casefold()
                if mod_path == target or mod_path.endswith(f"/{target}"):
                    return m.group(2).strip()
        return None

    if fname in {"uv.lock", "poetry.lock", "cargo.lock", "cargo.toml", "pyproject.toml"}:
        res = _extract_toml_pkg_version(text, target, file_name=fname)
        if res is not None:
            return res

    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        for match in _DEP_LINE_RE.finditer(clean):
            pkg = match.group(1).casefold()
            ver = (match.group(2) or match.group(3) or "").strip()
            if pkg == target and ver:
                return ver
    return None


@dataclass(frozen=True)
class CodeAnchor:
    """Typed code/repository anchor attached to a unified memory fact or rule."""

    file_path: str
    anchor_type: str = "file"
    symbol_name: str = ""
    line_start: int | None = None
    line_end: int | None = None
    content_hash: str = ""
    version_spec: str = ""
    commit_sha: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        atype = str(self.anchor_type or "file").strip().casefold()
        if atype not in ANCHOR_TYPES:
            raise ValueError(f"anchor_type must be one of {ANCHOR_TYPES}, got {atype!r}")
        object.__setattr__(self, "anchor_type", atype)
        object.__setattr__(self, "file_path", normalize_rel_path(self.file_path))

    @classmethod
    def coerce(cls, raw: "CodeAnchor | dict[str, Any] | str") -> "CodeAnchor":
        if isinstance(raw, CodeAnchor):
            return raw
        if isinstance(raw, str):
            if "::" in raw:
                fpath, sym = raw.split("::", 1)
                return cls(file_path=fpath, anchor_type="symbol", symbol_name=sym.strip())
            return cls(file_path=raw, anchor_type="file")
        if isinstance(raw, dict):
            atype = raw.get("anchor_type")
            if not atype:
                if raw.get("version_spec") or raw.get("package_name"):
                    atype = "package_version"
                elif raw.get("symbol_name"):
                    atype = "symbol"
                elif raw.get("line_start") is not None:
                    atype = "line_range"
                elif raw.get("commit_sha"):
                    atype = "git_commit"
                else:
                    atype = "file"
            sym = str(raw.get("symbol_name") or raw.get("package_name") or "")
            return cls(
                file_path=str(raw.get("file_path") or raw.get("path") or ""),
                anchor_type=str(atype),
                symbol_name=sym,
                line_start=raw.get("line_start"),
                line_end=raw.get("line_end"),
                content_hash=str(raw.get("content_hash") or ""),
                version_spec=str(raw.get("version_spec") or ""),
                commit_sha=str(raw.get("commit_sha") or ""),
                metadata=dict(raw.get("metadata") or {}),
            )
        raise ValueError(f"cannot coerce anchor from {type(raw).__name__}")


def capture_anchor(
    repo_root: str | Path,
    *,
    file_path: str | Path = "",
    symbol_name: str = "",
    line_start: int | None = None,
    line_end: int | None = None,
    package_name: str = "",
    commit_sha: str = "",
    anchor_type: str | None = None,
) -> CodeAnchor:
    """Capture a live content/AST/version/git-commit hash anchor from ``repo_root``."""
    rel = normalize_rel_path(file_path) if str(file_path or "").strip() else ""
    full = safe_resolve_under_root(repo_root, rel) if rel else Path(repo_root).resolve()
    text = full.read_text(encoding="utf-8", errors="replace") if (rel and full.is_file()) else ""
    eff_sha = get_git_head(repo_root) if (commit_sha.upper() == "HEAD" or (anchor_type == "git_commit" and not commit_sha)) else commit_sha

    if anchor_type == "git_commit" or (eff_sha and not rel and not package_name and not symbol_name and line_start is None):
        return CodeAnchor(
            file_path=rel,
            anchor_type="git_commit",
            content_hash=_sha256_text(text) if text else "",
            commit_sha=eff_sha,
        )
    if package_name:
        ver = extract_package_version(text, package_name, file_path=rel) or ""
        return CodeAnchor(
            file_path=rel,
            anchor_type="package_version",
            symbol_name=package_name,
            version_spec=ver,
            content_hash=_sha256_text(f"{package_name}:{ver}") if ver else "",
            commit_sha=eff_sha,
        )
    if symbol_name:
        sym_src = extract_symbol_source(text, symbol_name, suffix=full.suffix) if text else None
        return CodeAnchor(
            file_path=rel,
            anchor_type="symbol",
            symbol_name=symbol_name,
            content_hash=_hash_symbol_source(sym_src, suffix=full.suffix) if sym_src is not None else "",
            commit_sha=eff_sha,
        )
    if line_start is not None:
        lines = text.splitlines()
        s = max(1, int(line_start))
        e = int(line_end) if line_end is not None else s
        snippet = "\n".join(lines[s - 1 : e])
        return CodeAnchor(
            file_path=rel,
            anchor_type="line_range",
            line_start=s,
            line_end=e,
            content_hash=_sha256_text(snippet) if snippet else "",
            commit_sha=eff_sha,
        )
    return CodeAnchor(
        file_path=rel,
        anchor_type="git_commit" if eff_sha and not text else "file",
        content_hash=_sha256_text(text) if text else "",
        commit_sha=eff_sha,
    )


class CodeAnchorManager:
    """Stores fact-to-code anchors in SQLite/PG and detects drift -> marks facts ``stale``."""

    def __init__(self, store, ledger: UnifiedFactLedger):
        self.store = store
        self.ledger = ledger
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self.store.conn.execute(
            """CREATE TABLE IF NOT EXISTS fact_code_anchors (
                anchor_id TEXT PRIMARY KEY,
                fact_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                scope_key TEXT NOT NULL DEFAULT 'global',
                anchor_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                symbol_name TEXT NOT NULL DEFAULT '',
                line_start INTEGER,
                line_end INTEGER,
                content_hash TEXT NOT NULL DEFAULT '',
                version_spec TEXT NOT NULL DEFAULT '',
                commit_sha TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'fresh',
                created_at DOUBLE PRECISION NOT NULL,
                verified_at DOUBLE PRECISION NOT NULL
            )"""
        )
        self.store.conn.execute("CREATE INDEX IF NOT EXISTS idx_fca_fact ON fact_code_anchors(fact_id)")
        self.store.conn.execute("CREATE INDEX IF NOT EXISTS idx_fca_file ON fact_code_anchors(user_id, agent_id, file_path)")
        self.store.conn.execute("CREATE INDEX IF NOT EXISTS idx_fca_symbol ON fact_code_anchors(user_id, agent_id, symbol_name)")
        self.store.conn.commit()

    def attach(
        self,
        fact_id: str,
        anchors: list[CodeAnchor | dict[str, Any] | str] | tuple[CodeAnchor | dict[str, Any] | str, ...],
        *,
        user_id: str = "default",
        agent_id: str = "default",
        scope_key: str | None = None,
        repo_root: str | Path | None = None,
        timestamp: float | None = None,
    ) -> list[dict]:
        now = time.time() if timestamp is None else float(timestamp)
        norm_scope = normalize_scope_key(scope_key or (f"user:{user_id}" if user_id else "global"))
        attached: list[dict] = []
        for raw in anchors:
            anc = CodeAnchor.coerce(raw)
            if repo_root is not None and (
                (not anc.content_hash and anc.file_path)
                or (anc.anchor_type == "git_commit" and (not anc.commit_sha or anc.commit_sha.upper() == "HEAD"))
            ):
                captured = capture_anchor(
                    repo_root,
                    file_path=anc.file_path,
                    symbol_name=anc.symbol_name if anc.anchor_type == "symbol" else "",
                    line_start=anc.line_start,
                    line_end=anc.line_end,
                    package_name=anc.symbol_name if anc.anchor_type == "package_version" else "",
                    commit_sha=anc.commit_sha,
                    anchor_type=anc.anchor_type,
                )
                anc = CodeAnchor(
                    file_path=anc.file_path,
                    anchor_type=anc.anchor_type,
                    symbol_name=anc.symbol_name,
                    line_start=anc.line_start,
                    line_end=anc.line_end,
                    content_hash=anc.content_hash or captured.content_hash,
                    version_spec=anc.version_spec or captured.version_spec,
                    commit_sha=(captured.commit_sha if (not anc.commit_sha or anc.commit_sha.upper() == "HEAD") else anc.commit_sha),
                )
            aid = f"anc_{uuid.uuid4().hex[:14]}"
            self.store.conn.execute(
                """INSERT INTO fact_code_anchors(
                       anchor_id, fact_id, user_id, agent_id, scope_key, anchor_type,
                       file_path, symbol_name, line_start, line_end, content_hash,
                       version_spec, commit_sha, status, created_at, verified_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'fresh', ?, ?)""",
                (
                    aid,
                    fact_id,
                    user_id,
                    agent_id,
                    norm_scope,
                    anc.anchor_type,
                    anc.file_path,
                    anc.symbol_name,
                    anc.line_start,
                    anc.line_end,
                    anc.content_hash,
                    anc.version_spec,
                    anc.commit_sha,
                    now,
                    now,
                ),
            )
            attached.append(
                {
                    "anchor_id": aid,
                    "fact_id": fact_id,
                    "scope_key": norm_scope,
                    "anchor_type": anc.anchor_type,
                    "file_path": anc.file_path,
                    "symbol_name": anc.symbol_name,
                    "line_start": anc.line_start,
                    "line_end": anc.line_end,
                    "content_hash": anc.content_hash,
                    "version_spec": anc.version_spec,
                    "commit_sha": anc.commit_sha,
                    "status": "fresh",
                }
            )
        self.store.conn.commit()
        return attached

    def anchors_for_facts(self, fact_ids: list[str] | tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
        """Batch fetch code anchors for a small list of fact IDs (O(log N) via idx_fca_fact)."""
        clean_ids = [str(f) for f in fact_ids if f and not str(f).startswith("turn:")]
        if not clean_ids:
            return {}
        ph = ",".join("?" for _ in clean_ids)
        rows = self.store.conn.execute(
            f"SELECT * FROM fact_code_anchors WHERE fact_id IN ({ph}) ORDER BY created_at ASC",
            tuple(clean_ids),
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            grouped.setdefault(d["fact_id"], []).append(d)
        return grouped

    def list_anchors(
        self,
        *,
        fact_id: str | None = None,
        user_id: str = "default",
        agent_id: str | tuple[str, ...] | list[str] = "default",
        scope_chain: ScopeChain | None = None,
    ) -> list[dict]:
        a_clause, a_args = _agent_sql(agent_id, "a.")
        clauses = ["a.user_id=?", a_clause, "f.status='active'"]
        params: list[Any] = [user_id, *a_args]
        if fact_id is not None:
            clauses.append("a.fact_id=?")
            params.append(fact_id)
        if scope_chain is not None:
            ph = ",".join("?" for _ in scope_chain.scopes)
            clauses.append(f"a.scope_key IN ({ph})")
            params.extend(scope_chain.scopes)
        rows = self.store.conn.execute(
            f"""SELECT a.* FROM fact_code_anchors a
                JOIN memory_rules f ON f.id = a.fact_id
                WHERE {' AND '.join(clauses)}
                ORDER BY a.created_at ASC""",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]

    def verify_anchors(
        self,
        *,
        repo_root: str | Path | None = None,
        changed_files: list[str] | tuple[str, ...] | set[str] | None = None,
        file_contents: dict[str, str] | None = None,
        user_id: str = "default",
        agent_id: str | tuple[str, ...] | list[str] = "default",
        scope_chain: ScopeChain | None = None,
        fact_id: str | None = None,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """Verify anchors against workspace files / git commits / changed files and mark drifted facts ``stale``."""
        now = time.time() if timestamp is None else float(timestamp)
        anchors = self.list_anchors(
            fact_id=fact_id,
            user_id=user_id,
            agent_id=agent_id,
            scope_chain=scope_chain,
        )
        changed_norm = {normalize_rel_path(p) for p in (changed_files or ())}
        content_norm = {normalize_rel_path(k): v for k, v in (file_contents or {}).items()}
        root_path = Path(repo_root) if repo_root is not None else None
        git_head_cache: str | None = None

        by_fact: dict[str, list[dict]] = {}
        for row in anchors:
            by_fact.setdefault(row["fact_id"], []).append(row)

        stale_facts: list[dict[str, Any]] = []
        fresh_facts: list[str] = []

        for fid, fact_anchors in by_fact.items():
            reasons: list[str] = []
            for row in fact_anchors:
                drift: str | None = None
                try:
                    rel = normalize_rel_path(row["file_path"]) if row["file_path"] else ""
                except ValueError:
                    drift = f"invalid_path:{row['file_path']}"
                    rel = ""
                atype = row["anchor_type"]

                if drift is None and atype == "git_commit":
                    if root_path is not None and row["commit_sha"]:
                        changed = git_file_changed_since(root_path, row["commit_sha"], rel)
                        if changed is True:
                            if git_head_cache is None:
                                git_head_cache = get_git_head(root_path)
                            short_old = row["commit_sha"][:8]
                            short_new = (git_head_cache or "dirty")[:8]
                            if rel:
                                drift = f"git_commit_changed:{rel}@{short_old}->{short_new}"
                            else:
                                drift = f"git_head_changed:{short_old}->{short_new}"
                    elif rel and rel in changed_norm:
                        drift = f"file_changed:{rel}"
                elif drift is None:
                    # Load current file text if available from memory map or repo_root
                    text: str | None = None
                    file_exists = False
                    if rel in content_norm:
                        text = content_norm[rel]
                        file_exists = True
                    elif root_path is not None and rel:
                        try:
                            full = safe_resolve_under_root(root_path, rel)
                        except ValueError:
                            drift = f"path_escape:{rel}"
                            full = None
                        if full is not None and full.is_file():
                            text = full.read_text(encoding="utf-8", errors="replace")
                            file_exists = True

                    if drift is None and (root_path is not None or rel in content_norm):
                        if not file_exists:
                            drift = f"file_missing:{rel}"
                        elif atype == "package_version":
                            cur_ver = extract_package_version(text or "", row["symbol_name"], file_path=rel)
                            if cur_ver is None:
                                drift = f"package_removed:{row['symbol_name']}@{rel}"
                            elif row["version_spec"] and cur_ver != row["version_spec"]:
                                drift = f"package_version_changed:{row['symbol_name']}({row['version_spec']}->{cur_ver})"
                        elif atype == "symbol":
                            suf = Path(rel).suffix
                            sym_src = extract_symbol_source(text or "", row["symbol_name"], suffix=suf)
                            if sym_src is None:
                                drift = f"symbol_removed:{rel}::{row['symbol_name']}"
                            elif row["content_hash"] and _hash_symbol_source(sym_src, suffix=suf) != row["content_hash"]:
                                drift = f"symbol_modified:{rel}::{row['symbol_name']}"
                        elif atype == "line_range" and row["line_start"] is not None:
                            lines = (text or "").splitlines()
                            s = max(1, int(row["line_start"]))
                            e = int(row["line_end"]) if row["line_end"] is not None else s
                            snippet = "\n".join(lines[s - 1 : e])
                            if not snippet:
                                drift = f"lines_missing:{rel}:{s}-{e}"
                            elif row["content_hash"] and _sha256_text(snippet) != row["content_hash"]:
                                drift = f"lines_modified:{rel}:{s}-{e}"
                        else:
                            if row["content_hash"] and _sha256_text(text or "") != row["content_hash"]:
                                drift = f"file_modified:{rel}"
                    elif drift is None and rel and rel in changed_norm:
                        # Event-driven change notification without disk inspection
                        drift = f"file_changed:{rel}"

                new_status = "stale" if drift else "fresh"
                self.store.conn.execute(
                    "UPDATE fact_code_anchors SET status=?, verified_at=? WHERE anchor_id=?",
                    (new_status, now, row["anchor_id"]),
                )
                if drift:
                    reasons.append(drift)

            if reasons:
                reason_str = "; ".join(reasons)
                self.ledger.set_staleness(fid, staleness_status="stale", stale_reason=reason_str, timestamp=now)
                stale_facts.append({"fact_id": fid, "stale_reason": reason_str, "reasons": reasons})
            else:
                # Only promote back to fresh if explicitly verified against disk/content
                if root_path is not None or content_norm:
                    self.ledger.set_staleness(fid, staleness_status="fresh", stale_reason="", timestamp=now)
                fresh_facts.append(fid)

        self.store.conn.commit()
        return {
            "checked_anchors": len(anchors),
            "checked_facts": len(by_fact),
            "stale_count": len(stale_facts),
            "stale_facts": stale_facts,
            "fresh_facts": fresh_facts,
        }

    def find_by_context(
        self,
        *,
        active_files: list[str] | tuple[str, ...] = (),
        active_symbols: list[str] | tuple[str, ...] = (),
        user_id: str = "default",
        agent_id: str | tuple[str, ...] | list[str] = "default",
        scope_chain: ScopeChain | None = None,
        include_stale: bool = False,
        limit: int = 20,
    ) -> list[dict]:
        """O(log N) direct anchor lookup for C3 zero-LLM ambient context injection."""
        norm_files: list[str] = []
        for p in active_files:
            if not str(p).strip():
                continue
            try:
                norm_files.append(normalize_rel_path(p))
            except ValueError:
                continue
        norm_syms = [str(s).strip() for s in active_symbols if str(s).strip()]
        if not norm_files and not norm_syms:
            return []

        match_clauses: list[str] = []
        a_clause, a_args = _agent_sql(agent_id, "a.")
        params: list[Any] = [user_id, *a_args]
        if norm_files:
            ph = ",".join("?" for _ in norm_files)
            match_clauses.append(f"a.file_path IN ({ph})")
            params.extend(norm_files)
        if norm_syms:
            ph = ",".join("?" for _ in norm_syms)
            match_clauses.append(f"a.symbol_name IN ({ph})")
            params.extend(norm_syms)

        clauses = [
            "a.user_id=?",
            a_clause,
            "m.status='active'",
            f"({' OR '.join(match_clauses)})",
        ]
        if scope_chain is not None:
            ph = ",".join("?" for _ in scope_chain.scopes)
            clauses.append(f"m.scope_key IN ({ph})")
            params.extend(scope_chain.scopes)
        if not include_stale:
            clauses.append("m.staleness_status != 'stale'")
        params.append(int(limit))

        rows = self.store.conn.execute(
            f"""SELECT DISTINCT m.*, a.file_path AS matched_file, a.symbol_name AS matched_symbol
                FROM fact_code_anchors a
                JOIN memory_rules m ON m.id = a.fact_id
                WHERE {' AND '.join(clauses)}
                ORDER BY m.always_active DESC, m.updated_at DESC
                LIMIT ?""",
            tuple(params),
        ).fetchall()
        results: list[dict] = []
        seen: set[str] = set()
        for r in rows:
            decoded = UnifiedFactLedger._decode_row(r)
            fid = decoded["fact_id"]
            if fid in seen:
                continue
            seen.add(fid)
            decoded["id"] = fid
            decoded["anchor_hit"] = True
            results.append(decoded)
        return results
