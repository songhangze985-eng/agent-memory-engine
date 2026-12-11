#!/usr/bin/env python3
"""Executable repository invariant linter replacing unstructured prose rules.

Checks:
  E1  G3 zero `if profile` branching in `agentmem_core/core/`
  E2  Core/contrib isolation (no `contrib`, `qdrant_client`, `boto3` imports in core)
  E3  Deleted legacy v1 modules stay physically absent and unimported
  E4  Strict 6+1 table schema alignment (SQLite `RawFirstStore` + `PostgresStore`) and `chat_*` prefix
  E5  Declarative YAML profiles enforce G4 budgets (`enable_ambient_llm=False`, `max_question_llm_calls<=2`, M5 defaults)
  E6  Package rename & provenance protocol contracts (`pyproject.toml`, `memengine` shim, `eval/protocol.yaml`)
  E7  Workspace `/v3/workspaces/*` Pydantic `extra="forbid"`, `DecisionTool`, and prompt task-first ordering
  E9  Runtime prompt hygiene (`prompts/system2_reasoner.txt` slots, read-only rule, zero dead v1 jargon)
  E10 No duplicate function/method definitions in the same module or class scope
  E11 No raw SQL on `runtime_state` outside `agentmem_core/storage/` and no external access to `WriteCostLimiter._NS`
  E12 `MCPServer._inject_defaults` dynamically propagates `profile`/`repo_id`/`project_id`/`repo_root` for every `ToolSpec`
  E8  (--check-docs) Markdown doc hygiene: zero broken local links, zero deleted-v1 refs, zero weighted composite scores
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_CORE_6_PLUS_1 = frozenset(
    {
        "raw_turns",
        "memory_rules",
        "memory_fts",
        "memory_vectors",
        "exact_identifiers",
        "fact_code_anchors",
        "runtime_state",
    }
)

DELETED_V1_MODULES = (
    "agentmem_core/storage/sqlite.py",
    "agentmem_core/storage/lance.py",
    "agentmem_core/storage/chronicle.py",
    "agentmem_core/storage/workspace.py",
    "agentmem_core/consolidator.py",
    "agentmem_core/notebook.py",
    "agentmem_core/anchors.py",
    "agentmem_core/distance.py",
    "agentmem_core/zaxis.py",
    "agentmem_core/timeline.py",
    "agentmem_core/vfs/store.py",
    "agentmem_core/vfs/engine.py",
    "agentmem_core/vfs/index.py",
)

DELETED_V1_IMPORT_PREFIXES = (
    "agentmem_core.storage.sqlite",
    "agentmem_core.storage.lance",
    "agentmem_core.storage.chronicle",
    "agentmem_core.storage.workspace",
    "agentmem_core.consolidator",
    "agentmem_core.notebook",
    "agentmem_core.anchors",
    "agentmem_core.distance",
    "agentmem_core.zaxis",
    "agentmem_core.timeline",
    "agentmem_core.vfs.store",
    "agentmem_core.vfs.engine",
    "agentmem_core.vfs.index",
)


def _check_e1_no_profile_branching(root: Path) -> list[str]:
    violations: list[str] = []
    core_dir = root / "agentmem_core" / "core"
    profile_names = ("conversation", "conversational", "coding", "hybrid")
    for py_file in sorted(core_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                src = ast.unparse(node)
                if "profile" in src and any(f"'{p}'" in src or f'"{p}"' in src for p in profile_names):
                    rel = py_file.relative_to(root).as_posix()
                    violations.append(f"E1 {rel}:{node.lineno}: profile branch in core: {src}")
    return violations


def _check_e2_core_contrib_boundary(root: Path) -> list[str]:
    violations: list[str] = []
    forbidden = ("agentmem_core.contrib", "qdrant_client", "boto3")
    for sub in ("core", "views", "adapters", "storage"):
        directory = root / "agentmem_core" / sub
        for py_file in sorted(directory.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel = py_file.relative_to(root).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(alias.name == f or alias.name.startswith(f + ".") for f in forbidden):
                            violations.append(f"E2 {rel}:{node.lineno}: forbidden import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if any(node.module == f or node.module.startswith(f + ".") for f in forbidden):
                        violations.append(f"E2 {rel}:{node.lineno}: forbidden import from {node.module}")
    return violations


def _check_e3_deleted_v1_modules(root: Path) -> list[str]:
    violations: list[str] = []
    for rel in DELETED_V1_MODULES:
        if (root / rel).exists():
            violations.append(f"E3 {rel}: deleted legacy v1 module re-introduced")
    for py_file in sorted((root / "agentmem_core").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = py_file.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == p or alias.name.startswith(p + ".") for p in DELETED_V1_IMPORT_PREFIXES):
                        violations.append(f"E3 {rel}:{node.lineno}: imports deleted v1 module {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if any(node.module == p or node.module.startswith(p + ".") for p in DELETED_V1_IMPORT_PREFIXES):
                    violations.append(f"E3 {rel}:{node.lineno}: imports from deleted v1 module {node.module}")
    return violations


def _check_e4_schema_alignment(root: Path) -> list[str]:
    from agentmem_core.conversations import _SCHEMA as CHAT_SCHEMA
    from agentmem_core.storage.postgres import _PG_SCHEMA
    from agentmem_core.storage.raw_first import RawFirstStore

    violations: list[str] = []
    store = RawFirstStore(":memory:")
    try:
        actual_sqlite = set(store.table_names())
        if actual_sqlite != EXPECTED_CORE_6_PLUS_1:
            violations.append(
                f"E4 SQLite RawFirstStore tables={sorted(actual_sqlite)} != expected {sorted(EXPECTED_CORE_6_PLUS_1)}"
            )
        if store.schema_version() != 2:
            violations.append(f"E4 SQLite schema_version={store.schema_version()} != 2")
        if store.health_check().get("schema") != "raw-first-6+1-tables":
            violations.append(f"E4 SQLite health schema={store.health_check().get('schema')!r}")
    finally:
        store.close()

    pg_tables = {
        m.group(1)
        for m in re.finditer(r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z_]\w*)", _PG_SCHEMA, re.I)
    }
    if pg_tables != EXPECTED_CORE_6_PLUS_1:
        violations.append(
            f"E4 PostgresStore DDL tables={sorted(pg_tables)} != expected {sorted(EXPECTED_CORE_6_PLUS_1)}"
        )

    chat_tables = {
        m.group(1)
        for m in re.finditer(r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+([a-zA-Z_]\w*)", CHAT_SCHEMA, re.I)
    }
    bad_chat = sorted(t for t in chat_tables if not t.startswith("chat_"))
    if not chat_tables or bad_chat:
        violations.append(f"E4 conversations.py tables must all start with chat_ (bad={bad_chat})")
    return violations


def _check_e5_profiles_and_g4(root: Path) -> list[str]:
    from agentmem_core.core.profiles import load_profile

    violations: list[str] = []
    profiles_dir = root / "profiles"
    yamls = sorted(profiles_dir.glob("*.yaml"))
    if not yamls:
        return ["E5 profiles/: no declarative YAML profiles found"]
    for yml in yamls:
        spec = load_profile(yml)
        rel = yml.relative_to(root).as_posix()
        if spec.enable_ambient_llm:
            violations.append(f"E5 {rel}: enable_ambient_llm must be false (G4)")
        if spec.max_question_llm_calls > 2:
            violations.append(f"E5 {rel}: max_question_llm_calls={spec.max_question_llm_calls} > 2 (G4)")
        if spec.max_writes_per_window <= 0 or spec.write_window_seconds <= 0:
            violations.append(f"E5 {rel}: write budget bounds must be positive (G4)")
        if spec.recall.enable_bipolar:
            violations.append(f"E5 {rel}: enable_bipolar must default to false (M5)")
        if spec.recall.enable_recency_rerank:
            violations.append(f"E5 {rel}: enable_recency_rerank must default to false (M5)")
    return violations


def _check_e6_package_and_protocol(root: Path) -> list[str]:
    violations: list[str] = []
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject.get("project", {})
    if proj.get("name") != "agentmem-core":
        violations.append(f"E6 pyproject.toml: project.name={proj.get('name')!r} != 'agentmem-core'")
    scripts = proj.get("scripts", {})
    for bin_name in ("agentmem-core", "agentmem", "memengine"):
        if scripts.get(bin_name) != "agentmem_core.cli:main":
            violations.append(f"E6 pyproject.toml: script {bin_name!r} missing or wrong target")

    proto_text = (root / "eval" / "protocol.yaml").read_text(encoding="utf-8")
    for req_key in ("protocol_version:", "prompt_version:", "dev_ratio:", "seeds:", "sha256:"):
        if req_key not in proto_text:
            violations.append(f"E6 eval/protocol.yaml: missing required G5 field {req_key}")
    return violations


def _check_e7_workspace_api_contracts(root: Path) -> list[str]:
    from agentmem_core.conversation_runtime import model_messages

    violations: list[str] = []
    # 1. Verify every Pydantic BaseModel in adapters/conversations.py inherits Body (extra="forbid")
    conv_adapter = root / "agentmem_core" / "adapters" / "conversations.py"
    tree = ast.parse(conv_adapter.read_text(encoding="utf-8"), filename=str(conv_adapter))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name != "Body":
            bases = {ast.unparse(b) for b in node.bases}
            if not (bases & {"Body", "DecisionRequest"}):
                violations.append(f"E7 adapters/conversations.py:{node.lineno}: model {node.name} must inherit Body (extra='forbid')")

    # 2. Verify model_messages places current user task & reply directive BEFORE JSON evidence
    msgs = model_messages(
        {
            "role": {"name": "Bot", "instructions": "Be concise."},
            "memories": [],
            "profile": {},
            "history": [],
            "messages": [{"text": "evidence-marker"}],
        },
        "CURRENT-TASK-MARKER",
    )
    user_content = msgs[1]["content"]
    if user_content.find("CURRENT-TASK-MARKER") >= user_content.find("evidence-marker"):
        violations.append("E7 conversation_runtime.py: current user task must appear before retrieved JSON evidence")
    return violations


def _check_e9_runtime_prompt_hygiene(root: Path) -> list[str]:
    violations: list[str] = []
    prompt_path = root / "prompts" / "system2_reasoner.txt"
    if not prompt_path.is_file():
        return ["E9 prompts/system2_reasoner.txt: missing runtime prompt file"]
    text = prompt_path.read_text(encoding="utf-8")
    required_tokens = (
        "慢系统综合推理与作答器",
        "只读隔离",
        "{query_type}",
        "{temporal_intent}",
        "{matched_entities}",
        "{retrieved_top_k_memories}",
        "{context_bundle}",
        "{citation_index}",
        "{user_question}",
    )
    for tok in required_tokens:
        if tok not in text:
            violations.append(f"E9 prompts/system2_reasoner.txt: missing required contract token {tok!r}")
    for dead_jargon in ("3D 记忆引擎", "毒圈边界", "Z 桶", "POISON_BELT", "POISON_CIRCLE"):
        if dead_jargon in text:
            violations.append(f"E9 prompts/system2_reasoner.txt: contains dead v1 jargon {dead_jargon!r}")
    return violations


def _is_overload_or_property_accessor(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr in {"overload", "setter", "deleter", "getter"}:
            return True
    return False


def _check_e10_no_duplicate_definitions(root: Path) -> list[str]:
    violations: list[str] = []

    def _scan_body(body: list[ast.stmt], rel: str, scope_label: str) -> None:
        seen: dict[str, int] = {}
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_overload_or_property_accessor(stmt):
                    continue
                if stmt.name in seen:
                    violations.append(
                        f"E10 {rel}:{stmt.lineno}: duplicate definition {scope_label}{stmt.name} "
                        f"(first defined at line {seen[stmt.name]})"
                    )
                else:
                    seen[stmt.name] = stmt.lineno
            elif isinstance(stmt, ast.ClassDef):
                _scan_body(stmt.body, rel, f"{scope_label}{stmt.name}.")

    for py_file in sorted((root / "agentmem_core").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = py_file.relative_to(root).as_posix()
        _scan_body(tree.body, rel, "")
    return violations


def _check_e11_runtime_state_encapsulation(root: Path) -> list[str]:
    violations: list[str] = []
    raw_sql_re = re.compile(r"\b(?:FROM|INTO|UPDATE|TABLE(?:\s+IF\s+NOT\s+EXISTS)?)\s+runtime_state\b", re.I)
    for py_file in sorted((root / "agentmem_core").rglob("*.py")):
        rel = py_file.relative_to(root).as_posix()
        text = py_file.read_text(encoding="utf-8")
        if not rel.startswith("agentmem_core/storage/"):
            for lno, line in enumerate(text.splitlines(), start=1):
                if raw_sql_re.search(line):
                    violations.append(
                        f"E11 {rel}:{lno}: raw SQL on runtime_state outside storage/; "
                        "use store.get_runtime_state/set_runtime_state/list_runtime_state"
                    )
        if rel != "agentmem_core/core/signals.py":
            tree = ast.parse(text, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "_NS":
                    violations.append(
                        f"E11 {rel}:{node.lineno}: external access to private ._NS; "
                        "use WriteCostLimiter.inspect_usage()"
                    )
    return violations


def _check_e12_mcp_default_injection(root: Path) -> list[str]:
    from agentmem_core.adapters.mcp_server import MCPServer
    from agentmem_core.adapters.registry import TOOL_SPECS_BY_NAME
    from agentmem_core.core.engine import UnifiedMemoryEngine

    violations: list[str] = []
    engine = UnifiedMemoryEngine(":memory:")
    try:
        srv = MCPServer(
            engine,
            profile="coding",
            repo_id="lint-repo",
            project_id="lint-proj",
            repo_root="/tmp/lint-root",
        )
        for name, spec in sorted(TOOL_SPECS_BY_NAME.items()):
            injected = srv._inject_defaults(name, {})
            params = spec.parameters
            if "repo_id" in params and injected.get("repo_id") != "lint-repo":
                violations.append(f"E12 MCPServer._inject_defaults missed repo_id for tool {name!r}")
            if "project_id" in params and injected.get("project_id") != "lint-proj":
                violations.append(f"E12 MCPServer._inject_defaults missed project_id for tool {name!r}")
            if "repo_root" in params and injected.get("repo_root") != "/tmp/lint-root":
                violations.append(f"E12 MCPServer._inject_defaults missed repo_root for tool {name!r}")
            if (
                "profile" in params
                and params["profile"].get("default") is not None
                and injected.get("profile") != "coding"
            ):
                violations.append(f"E12 MCPServer._inject_defaults missed profile for tool {name!r}")
    finally:
        engine.close()
    return violations


def _check_e8_doc_hygiene(root: Path) -> list[str]:
    violations: list[str] = []
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", ".cache"}
    dead_doc_refs = (
        "notebook_layout.txt",
        "POISON_CIRCLE",
        "POISON_BELT",
        "memengine/storage/sqlite.py",
        "storage/sqlite.py",
        "memory_links",
        "core_profiles",
        "working_tasks",
        "fact_anchors",
        "加权综合分",
    )
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    for md_file in sorted(root.rglob("*.md")):
        if any(part in skip_dirs for part in md_file.parts):
            continue
        rel = md_file.relative_to(root).as_posix()
        content = md_file.read_text(encoding="utf-8", errors="replace")
        # Broken relative links
        for lno, line in enumerate(content.splitlines(), start=1):
            for match in link_re.finditer(line):
                target = match.group(1).strip()
                if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_path = target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (md_file.parent / target_path).resolve()
                if not resolved.exists():
                    violations.append(f"E8 {rel}:{lno}: broken local markdown link -> {target}")
            for term in dead_doc_refs:
                if term in line:
                    violations.append(f"E8 {rel}:{lno}: stale deleted-v1 reference {term!r}")
    return violations


def run_linter(root: Path = REPO_ROOT, *, check_docs: bool = False) -> list[str]:
    checks = [
        _check_e1_no_profile_branching,
        _check_e2_core_contrib_boundary,
        _check_e3_deleted_v1_modules,
        _check_e4_schema_alignment,
        _check_e5_profiles_and_g4,
        _check_e6_package_and_protocol,
        _check_e7_workspace_api_contracts,
        _check_e9_runtime_prompt_hygiene,
        _check_e10_no_duplicate_definitions,
        _check_e11_runtime_state_encapsulation,
        _check_e12_mcp_default_injection,
    ]
    if check_docs:
        checks.append(_check_e8_doc_hygiene)
    violations: list[str] = []
    for fn in checks:
        violations.extend(fn(root))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--check-docs", action="store_true", help="Also run E8 markdown link & dead-v1-reference hygiene")
    args = parser.parse_args(argv)
    violations = run_linter(args.root.resolve(), check_docs=args.check_docs)
    if violations:
        for item in violations:
            print(f"FAIL: {item}", file=sys.stderr)
        print(f"\nRepo invariant linter failed with {len(violations)} violation(s).", file=sys.stderr)
        return 1
    scope_label = "E1-E12 (including doc hygiene)" if args.check_docs else "E1-E7, E9-E12 (code/schema/profile/prompt)"
    print(f"OK: all repository invariants passed ({scope_label}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
