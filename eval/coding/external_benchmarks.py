"""Protocol-verified, zero-leakage adapters for SWE-Bench-CL (continual learning) and SWE-ContextBench."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentmem_core import CodeAnchor, UnifiedMemoryEngine
from agentmem_core.core.code_anchors import normalize_rel_path
from agentmem_core.identifiers import extract_identifiers

_PROBLEM_FILE_RE = re.compile(
    r"\b([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|mjs|cjs|go|rs|java|c|cc|cpp|h|hpp|cs|rb|php|toml|json|yaml|yml|sql|sh))\b"
)
_PROBLEM_SYMBOL_RE = re.compile(
    r"(?:::([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)|`([A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)?)(?:\(\))?`)"
)


@dataclass(frozen=True)
class SWECLTask:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    gold_files: tuple[str, ...]
    gold_fix_summary: str = ""
    order_index: int = 0


def extract_problem_hints(problem_statement: str) -> tuple[list[str], list[str]]:
    """Extract candidate file paths and symbol hints strictly from ``problem_statement``.

    Zero access to ``gold_files`` or future patches (prevents oracle leakage).
    """
    files: list[str] = []
    seen_f: set[str] = set()
    for m in _PROBLEM_FILE_RE.finditer(problem_statement or ""):
        try:
            rel = normalize_rel_path(m.group(1))
        except ValueError:
            continue
        if rel and rel not in seen_f:
            seen_f.add(rel)
            files.append(rel)

    syms: list[str] = []
    seen_s: set[str] = set()
    for m in _PROBLEM_SYMBOL_RE.finditer(problem_statement or ""):
        cand = (m.group(1) or m.group(2) or "").strip()
        if cand and cand not in seen_s and not _PROBLEM_FILE_RE.fullmatch(cand):
            seen_s.add(cand)
            syms.append(cand)
    for ident in extract_identifiers(problem_statement or ""):
        val = ident.ident.strip()
        if val and val not in seen_s and not _PROBLEM_FILE_RE.fullmatch(val):
            seen_s.add(val)
            syms.append(val)
    return files, syms


def load_swebench_cl_jsonl(path: str | Path) -> list[SWECLTask]:
    """Load and validate a chronologically ordered SWE-Bench-CL JSONL stream."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"SWE-Bench-CL dataset not found: {p}")
    tasks: list[SWECLTask] = []
    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        for req in ("instance_id", "repo", "problem_statement"):
            if req not in row:
                raise ValueError(f"SWE-Bench-CL protocol error at line {idx + 1}: missing '{req}'")
        gold_files = tuple(str(f) for f in (row.get("gold_files") or row.get("modified_files") or ()))
        tasks.append(
            SWECLTask(
                instance_id=str(row["instance_id"]),
                repo=str(row["repo"]),
                base_commit=str(row.get("base_commit") or ""),
                problem_statement=str(row["problem_statement"]),
                gold_files=gold_files,
                gold_fix_summary=str(row.get("gold_fix_summary") or row.get("patch_summary") or ""),
                order_index=int(row.get("order_index", idx)),
            )
        )
    tasks.sort(key=lambda t: t.order_index)
    return tasks


def evaluate_swe_context_stream(
    tasks: list[SWECLTask],
    *,
    engine: UnifiedMemoryEngine,
    user_id: str = "swe-eval",
) -> dict[str, Any]:
    """Evaluate leak-free continual context recall/precision and forward transfer on a SWE stream.

    STRICT ZERO-LEAKAGE PROTOCOL:
    Retrieval uses ONLY ``task.problem_statement`` (and file/symbol hints extracted from it) —
    never ``task.gold_files``. ``task.gold_files`` is revealed ONLY AFTER retrieval to score
    context recall/precision and record resolved experience for subsequent tasks.
    """
    hits = 0
    precision_sum = 0.0
    recall_sum = 0.0
    evaluated = 0
    scored_tasks = 0
    implicit_path_tasks = 0
    implicit_path_hits = 0
    latencies_ms: list[float] = []

    for task in tasks:
        # Leak-free query hints strictly from problem_statement
        inferred_files, inferred_syms = extract_problem_hints(task.problem_statement)
        amb = engine.ambient_context(
            task.problem_statement,
            active_files=inferred_files,
            active_symbols=inferred_syms,
            user_id=user_id,
            repo_id=task.repo,
            profile="coding",
        )
        latencies_ms.append(float(amb["ambient_ms"]))

        retrieved_files: set[str] = set()
        for item in amb["items"]:
            mf = str(item.get("matched_file") or "").strip()
            if mf:
                retrieved_files.add(mf)
            for af in item.get("anchor_files") or ():
                if str(af).strip():
                    retrieved_files.add(str(af).strip())

        gold_set = set(task.gold_files)
        if evaluated > 0 and gold_set:
            scored_tasks += 1
            inter = len(retrieved_files & gold_set)
            rec = inter / len(gold_set)
            prec = inter / len(retrieved_files) if retrieved_files else 0.0
            recall_sum += rec
            precision_sum += prec
            if inter > 0:
                hits += 1
            if not (set(inferred_files) & gold_set):
                implicit_path_tasks += 1
                if inter > 0:
                    implicit_path_hits += 1

        # Post-resolution experience write (only AFTER evaluation of this task)
        if task.gold_fix_summary:
            _, fix_syms = extract_problem_hints(task.problem_statement + "\n" + task.gold_fix_summary)
            anchors = [CodeAnchor(file_path=f, commit_sha=task.base_commit) for f in task.gold_files]
            if task.gold_files and fix_syms:
                for sym in fix_syms[:3]:
                    anchors.append(CodeAnchor(file_path=task.gold_files[0], anchor_type="symbol", symbol_name=sym, commit_sha=task.base_commit))
            engine.ingest_rule(
                f"/swe/{task.instance_id}.md",
                title=f"Resolved {task.instance_id}",
                trigger_condition=task.problem_statement[:220],
                action=task.gold_fix_summary,
                verification_result=f"Verified at commit {task.base_commit or 'HEAD'}",
                user_id=user_id,
                repo_id=task.repo,
                scope_key=f"repo:{task.repo}",
                anchors=anchors,
            )
        evaluated += 1

    denom = max(1, scored_tasks)
    return {
        "tasks_processed": evaluated,
        "scored_tasks": scored_tasks,
        "oracle_leakage": False,
        "forward_transfer_hit_rate": round(hits / denom, 4),
        "avg_context_recall": round(recall_sum / denom, 4),
        "avg_context_precision": round(precision_sum / denom, 4),
        "implicit_path_tasks": implicit_path_tasks,
        "implicit_path_hit_rate": round(implicit_path_hits / max(1, implicit_path_tasks), 4) if implicit_path_tasks else None,
        "avg_ambient_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
    }
