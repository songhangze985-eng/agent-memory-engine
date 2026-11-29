"""Phase 3 real-repo Git + multi-process CLI Hook & leak-free SWE-ContextBench evaluation (G2)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from agentmem_core import CodeAnchor, UnifiedMemoryEngine, capture_anchor
from agentmem_core.hosts import install_git_hooks
from eval.coding.external_benchmarks import SWECLTask, evaluate_swe_context_stream


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _cli(db_path: Path, *args: str, stdin_payload: dict | None = None) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "agentmem_core.cli", "--db-url", str(db_path), *args]
    proc = subprocess.run(
        cmd,
        input=json.dumps(stdin_payload) if stdin_payload is not None else None,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def run_real_repo_eval() -> dict[str, Any]:
    """Run end-to-end real Git repo, multi-language AST/brace, multi-process Hook, and leak-free SWE checks."""
    with tempfile.TemporaryDirectory(prefix="agentmem_p3_realrepo_") as td:
        root = Path(td)
        repo = root / "polyglot_repo"
        repo.mkdir()
        db_path = repo / ".agentmem" / "memory.db"
        db_path.parent.mkdir(parents=True)

        # 1. Initialize real Git repo with Python, TypeScript, Go, Rust + lockfiles
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.email", "eval@agentmem.local")
        _git(repo, "config", "user.name", "AgentMem Eval")

        (repo / "src").mkdir()
        (repo / "src" / "auth.py").write_text(
            "def verify_token(tok: str) -> bool:\n"
            "    return tok.startswith('v1_')\n\n"
            "def format_banner(name: str) -> str:\n"
            "    return f'Hello {name}'\n",
            encoding="utf-8",
        )
        (repo / "src" / "client.ts").write_text(
            "export async function fetchWithRetry(url: string): Promise<string> {\n"
            "  const msg = \"brace } inside string\";\n"
            "  return `${url}:${msg}`;\n"
            "}\n\n"
            "export function unrelatedHelper(x: number): number {\n"
            "  return x + 1;\n"
            "}\n",
            encoding="utf-8",
        )
        (repo / "src" / "server.go").write_text(
            "package server\n\n"
            "type Router struct{}\n\n"
            "func (r *Router) HandleAuth(tok string) bool {\n"
            "    return len(tok) > 3\n"
            "}\n\n"
            "func HealthPing() string {\n"
            "    return \"ok\"\n"
            "}\n",
            encoding="utf-8",
        )
        (repo / "src" / "engine.rs").write_text(
            "pub struct Parser<'a> { pub input: &'a str }\n\n"
            "impl<'a> Parser<'a> {\n"
            "    pub fn parse_header(&self) -> bool {\n"
            "        let raw = r#\"{\"k\": 1}\"#;\n"
            "        self.input.len() > raw.len()\n"
            "    }\n"
            "}\n\n"
            "pub fn sibling_fn() -> i32 {\n"
            "    7\n"
            "}\n",
            encoding="utf-8",
        )
        (repo / "uv.lock").write_text(
            'version = 1\n\n[[package]]\nname = "pydantic"\nversion = "1.10.15"\n',
            encoding="utf-8",
        )
        (repo / "package-lock.json").write_text(
            json.dumps({"lockfileVersion": 3, "packages": {"node_modules/zod": {"version": "3.22.4"}}}),
            encoding="utf-8",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "initial polyglot repo")
        base_sha = _git(repo, "rev-parse", "HEAD")

        # 2. Multi-process Claude Code Hook replay: fail -> Edit(symbol extracted!) -> pass -> new-session recall
        fail_out = _cli(
            db_path,
            "host", "hook", "claude-code", "PostToolUse",
            "--repo-root", str(repo), "--user-id", "dev", "--repo-id", "polyglot",
            stdin_payload={
                "session_id": "sess-1",
                "tool_name": "Bash",
                "tool_input": {"command": "pytest tests/test_auth.py"},
                "tool_response": {
                    "stderr": 'File "src/auth.py", line 2, in verify_token\nAssertionError: missing v1_ prefix',
                    "exit_code": 1,
                },
            },
        )
        edit_out = _cli(
            db_path,
            "host", "hook", "claude-code", "PostToolUse",
            "--repo-root", str(repo), "--user-id", "dev", "--repo-id", "polyglot",
            stdin_payload={
                "session_id": "sess-1",
                "tool_name": "Edit",
                "tool_input": {
                    "file_path": str(repo / "src" / "auth.py"),
                    "old_string": "return tok.startswith('v1_')",
                    "new_string": "return tok.startswith('v1_')",
                },
                "tool_response": {"stdout": "ok", "exit_code": 0},
            },
        )
        pass_out = _cli(
            db_path,
            "host", "hook", "claude-code", "PostToolUse",
            "--repo-root", str(repo), "--user-id", "dev", "--repo-id", "polyglot",
            stdin_payload={
                "session_id": "sess-1",
                "tool_name": "Bash",
                "tool_input": {"command": "uv run pytest tests/test_auth.py"},
                "tool_response": {"stdout": "1 passed", "exit_code": 0},
            },
        )
        prompt_out = _cli(
            db_path,
            "host", "hook", "claude-code", "UserPromptSubmit",
            "--repo-root", str(repo), "--user-id", "dev", "--repo-id", "polyglot",
            stdin_payload={
                "session_id": "sess-2",
                "prompt": "Fix failing test in src/auth.py `verify_token`",
            },
        )
        multiprocess_reuse_ok = (
            fail_out["result"]["signal"] == "failure_buffered"
            and "verify_token" in (edit_out.get("edited_symbols") or ())
            and pass_out["result"]["signal"] == "fail_to_pass"
            and pass_out["result"]["written"] is True
            and any(a["anchor_type"] == "symbol" and a["symbol_name"] == "verify_token" for a in pass_out["result"]["anchors"])
            and prompt_out["meta"]["llm_calls"] == 0
            and "uv run pytest" in prompt_out["hookSpecificOutput"]["additionalContext"]
        )

        # 3. False-staleness test across 4 languages (comment + sibling edits MUST yield 0% false staleness)
        eng = UnifiedMemoryEngine(db_path, profile="coding")
        try:
            polyglot_rules = [
                ("py", "src/auth.py", "verify_token"),
                ("ts", "src/client.ts", "fetchWithRetry"),
                ("go", "src/server.go", "Router.HandleAuth"),
                ("rs", "src/engine.rs", "Parser::parse_header"),
            ]
            rule_ids: dict[str, str] = {}
            for lang, fpath, sym in polyglot_rules:
                anc = capture_anchor(repo, file_path=fpath, symbol_name=sym)
                w = eng.ingest_rule(
                    f"/polyglot/{lang}.md",
                    title=f"{lang} rule for {sym}",
                    trigger_condition=f"Editing {sym}",
                    action=f"Preserve {sym} contract",
                    user_id="dev",
                    repo_id="polyglot",
                    anchors=[anc],
                    repo_root=repo,
                )
                rule_ids[lang] = w["fact_id"]

            # Lockfile & git_commit anchors
            lock_w = eng.ingest_rule(
                "/polyglot/lock_uv.md",
                title="Pydantic v1 lock",
                trigger_condition="Serializing models",
                action="Use .dict() on pydantic 1.10.15",
                user_id="dev",
                repo_id="polyglot",
                anchors=[capture_anchor(repo, file_path="uv.lock", package_name="pydantic")],
                repo_root=repo,
            )
            git_w = eng.ingest_rule(
                "/polyglot/git_commit_rule.md",
                title="Git commit pinned rule",
                trigger_condition="Client retry behavior",
                action="Checked at initial commit",
                user_id="dev",
                repo_id="polyglot",
                anchors=[capture_anchor(repo, file_path="src/client.ts", commit_sha=base_sha, anchor_type="git_commit")],
                repo_root=repo,
            )
        finally:
            eng.close()

        # Perform comment + sibling-function edits across all 4 languages
        (repo / "src" / "auth.py").write_text(
            "# module comment added\n"
            "def verify_token(tok: str) -> bool:\n"
            "    # inner comment should NOT cause false staleness\n"
            "    return tok.startswith('v1_')\n\n"
            "def format_banner(name: str) -> str:\n"
            "    return f'Hi {name}!'  # sibling edited\n",
            encoding="utf-8",
        )
        (repo / "src" / "client.ts").write_text(
            "// top comment\n"
            "export async function fetchWithRetry(url: string): Promise<string> {\n"
            "  /* inner block comment */\n"
            "  const msg = \"brace } inside string\";\n"
            "  return `${url}:${msg}`;\n"
            "}\n\n"
            "export function unrelatedHelper(x: number): number {\n"
            "  return x + 99;\n"
            "}\n",
            encoding="utf-8",
        )
        (repo / "src" / "server.go").write_text(
            "package server\n\n"
            "type Router struct{}\n\n"
            "// doc comment\n"
            "func (r *Router) HandleAuth(tok string) bool {\n"
            "    // inner comment\n"
            "    return len(tok) > 3\n"
            "}\n\n"
            "func HealthPing() string {\n"
            "    return \"healthy\"\n"
            "}\n",
            encoding="utf-8",
        )
        (repo / "src" / "engine.rs").write_text(
            "pub struct Parser<'a> { pub input: &'a str }\n\n"
            "impl<'a> Parser<'a> {\n"
            "    pub fn parse_header(&self) -> bool {\n"
            "        // rust inner comment\n"
            "        let raw = r#\"{\"k\": 1}\"#;\n"
            "        self.input.len() > raw.len()\n"
            "    }\n"
            "}\n\n"
            "pub fn sibling_fn() -> i32 {\n"
            "    42\n"
            "}\n",
            encoding="utf-8",
        )

        # Verify the 4 symbol-anchored rules stayed FRESH (0% false staleness)
        false_stale = 0
        eng = UnifiedMemoryEngine(db_path, profile="coding")
        try:
            for lang, fid in rule_ids.items():
                chk = eng.verify_anchors(repo_root=repo, user_id="dev", fact_id=fid)
                if chk["stale_count"] > 0:
                    false_stale += 1
        finally:
            eng.close()
        false_staleness_rate = round(false_stale / len(rule_ids), 4)

        # 4. Install real Git post-checkout hook and test real branch checkout + true drift detection
        install_git_hooks(
            repo,
            db_path=db_path,
            user_id="dev",
            repo_id="polyglot",
            command=f"{sys.executable} -m agentmem_core.cli",
        )
        _git(repo, "checkout", "-b", "upgrade-v2")
        (repo / "src" / "client.ts").write_text(
            "export async function fetchWithRetry(url: string): Promise<string> {\n"
            "  return `${url}:v2_changed`;\n"
            "}\n",
            encoding="utf-8",
        )
        (repo / "uv.lock").write_text(
            'version = 1\n\n[[package]]\nname = "pydantic"\nversion = "2.7.1"\n',
            encoding="utf-8",
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "upgrade client & pydantic lockfile")
        # Trigger post-checkout hook by switching to a detached/new branch checkout on this commit
        _git(repo, "checkout", "-b", "verify-hook-run")

        eng = UnifiedMemoryEngine(db_path, profile="coding")
        try:
            ts_meta = eng.ledger.get_meta(rule_ids["ts"])
            lock_meta = eng.ledger.get_meta(lock_w["fact_id"])
            git_meta = eng.ledger.get_meta(git_w["fact_id"])
            true_drift_hits = sum(
                1 for m in (ts_meta, lock_meta, git_meta)
                if m and m.get("staleness_status") == "stale"
            )
            true_drift_rate = round(true_drift_hits / 3.0, 4)
        finally:
            eng.close()

        # 5. Zero-leakage SWE-ContextBench continual stream (including implicit-path tasks!)
        swe_tasks = [
            SWECLTask(
                instance_id="acme__1",
                repo="acme/billing",
                base_commit="111aaa",
                problem_statement="Fix Decimal rounding overflow in invoice_subtotal_cents during multi-currency tax calculation",
                gold_files=("billing/tax.py",),
                gold_fix_summary="Quantize invoice_subtotal_cents with ROUND_HALF_UP before applying FX rate",
                order_index=1,
            ),
            SWECLTask(
                instance_id="acme__2",
                repo="acme/billing",
                base_commit="222bbb",
                # Deliberately does NOT mention billing/tax.py — tests true zero-leakage retrieval!
                problem_statement="Multi-currency tax calculation still triggers rounding overflow in invoice_subtotal_cents for JPY",
                gold_files=("billing/tax.py",),
                gold_fix_summary="Skip 2-decimal quantize for zero-decimal currencies like JPY",
                order_index=2,
            ),
            SWECLTask(
                instance_id="acme__3",
                repo="acme/billing",
                base_commit="333ccc",
                problem_statement="Add exponential jitter to retry_webhook_delivery in billing/webhooks.py",
                gold_files=("billing/webhooks.py",),
                gold_fix_summary="Add uniform jitter in retry_webhook_delivery",
                order_index=3,
            ),
            SWECLTask(
                instance_id="acme__4",
                repo="acme/billing",
                base_commit="444ddd",
                # Deliberately omits billing/webhooks.py!
                problem_statement="Cap max backoff delay for retry_webhook_delivery when downstream returns 429",
                gold_files=("billing/webhooks.py",),
                gold_fix_summary="Honor Retry-After header and cap retry_webhook_delivery at 60s",
                order_index=4,
            ),
        ]
        swe_eng = UnifiedMemoryEngine(root / "swe_leakfree.db", profile="coding")
        try:
            swe_res = evaluate_swe_context_stream(swe_tasks, engine=swe_eng)
        finally:
            swe_eng.close()

        passed = (
            multiprocess_reuse_ok
            and false_staleness_rate < 0.05
            and true_drift_rate == 1.0
            and swe_res["oracle_leakage"] is False
            and swe_res["forward_transfer_hit_rate"] >= 0.5
            and (swe_res["implicit_path_hit_rate"] or 0.0) >= 0.5
        )
        return {
            "gate_status": "PASS" if passed else "FAIL",
            "multiprocess_hook_reuse": multiprocess_reuse_ok,
            "polyglot_false_staleness_rate": false_staleness_rate,
            "git_hook_true_drift_detection_rate": true_drift_rate,
            "leak_free_swe_stream": swe_res,
        }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 3 real-repo Git + multi-process Hook + leak-free SWE eval")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    report = run_real_repo_eval()
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["gate_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
