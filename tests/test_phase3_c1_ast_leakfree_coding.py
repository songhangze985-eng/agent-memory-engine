"""Phase 3 tests: multi-language AST/brace C1 anchors, git_commit & lockfile drift,
diff/traceback symbol extraction, non-destructive git hooks, and zero-leakage SWE-ContextBench.
"""
from __future__ import annotations

import json
import subprocess
import sys

from agentmem_core import CodeAnchor, UnifiedMemoryEngine, capture_anchor
from agentmem_core.core.code_anchors import (
    extract_package_version,
    extract_symbol_source,
    find_enclosing_symbols,
    list_symbols_in_source,
    set_treesitter_extractor,
)
from agentmem_core.hosts import handle_claude_code_hook, install_git_hooks
from eval.coding.external_benchmarks import SWECLTask, evaluate_swe_context_stream, extract_problem_hints
from eval.coding.real_repo_eval import run_real_repo_eval


def test_multilang_brace_scope_parser_ignores_comments_and_strings():
    ts_src = """
// function fakeCommented() { return 0; }
export class AuthClient {
  /* method inside comment: fakeMethod() {} */
  async verifyToken(tok: string): Promise<boolean> {
    const trap = "fake } brace { inside string";
    const tpl = `template } ${tok}`;
    return tpl.startsWith("template");
  }

  helperMethod(x: number): number {
    return x + 1;
  }
}

export const retryCall = async (n: number): Promise<number> => {
  if (n > 0) {
    return n * 2;
  }
  return 0;
};
"""
    syms = list_symbols_in_source(ts_src, suffix=".ts")
    qnames = {s["qualified_name"] for s in syms}
    assert "AuthClient" in qnames
    assert "AuthClient.verifyToken" in qnames
    assert "AuthClient.helperMethod" in qnames
    assert "retryCall" in qnames
    assert "fakeCommented" not in qnames
    assert "fakeMethod" not in qnames

    slice_verify = extract_symbol_source(ts_src, "AuthClient.verifyToken", suffix=".ts")
    assert slice_verify is not None
    assert "tpl.startsWith" in slice_verify
    assert "helperMethod" not in slice_verify

    go_src = """
package api

type Server struct {
    Addr string
}

func (s *Server) HandleHealth(code int) string {
    msg := `raw } brace`
    return msg
}

func ParsePort(raw string) int {
    return 8080
}
"""
    go_slice = extract_symbol_source(go_src, "Server.HandleHealth", suffix=".go")
    assert go_slice is not None and "raw } brace" in go_slice and "ParsePort" not in go_slice

    rs_src = """
pub struct Lexer<'a> {
    src: &'a str,
}

impl<'a> Lexer<'a> {
    pub fn next_token(&mut self) -> &'a str {
        let raw = r#"{"a": "}"}"#;
        let ch = '}';
        let _ = (raw, ch);
        self.src
    }
}

pub fn standalone_fn() -> usize {
    42
}
"""
    rs_slice = extract_symbol_source(rs_src, "Lexer::next_token", suffix=".rs")
    assert rs_slice is not None and "self.src" in rs_slice and "standalone_fn" not in rs_slice
    assert find_enclosing_symbols(rs_src, [8], suffix=".rs") == ["Lexer::next_token"]


def test_pluggable_treesitter_hook_takes_priority_and_resets():
    called = []

    def fake_ts(text: str, symbol: str, suffix: str) -> str | None:
        called.append((symbol, suffix))
        return f"TS_SLICE:{symbol}"

    set_treesitter_extractor(fake_ts)
    try:
        assert extract_symbol_source("fn demo() {}", "demo", suffix=".rs") == "TS_SLICE:demo"
        assert called == [("demo", ".rs")]
    finally:
        set_treesitter_extractor(None)


def test_lockfile_and_manifest_parsers():
    uv_lock = 'version = 1\n\n[[package]]\nname = "fastapi"\nversion = "0.115.4"\n'
    assert extract_package_version(uv_lock, "fastapi", file_path="uv.lock") == "0.115.4"

    poetry_lock = '[[package]]\nname = "pydantic"\nversion = "2.9.2"\n'
    assert extract_package_version(poetry_lock, "pydantic", file_path="poetry.lock") == "2.9.2"

    pkg_lock = json.dumps({
        "lockfileVersion": 3,
        "packages": {
            "node_modules/react": {"version": "18.3.1"},
            "node_modules/a/node_modules/zod": {"version": "3.23.8"},
        },
    })
    assert extract_package_version(pkg_lock, "react", file_path="package-lock.json") == "18.3.1"
    assert extract_package_version(pkg_lock, "zod", file_path="package-lock.json") == "3.23.8"

    go_mod = "module example.com/app\n\nrequire (\n\tgithub.com/gin-gonic/gin v1.10.0 // indirect\n)\n"
    assert extract_package_version(go_mod, "github.com/gin-gonic/gin", file_path="go.mod") == "v1.10.0"
    assert extract_package_version(go_mod, "gin", file_path="go.mod") == "v1.10.0"

    cargo_toml = '[dependencies]\nserde = { version = "1.0.210", features = ["derive"] }\ntokio = "1.40"\n'
    assert extract_package_version(cargo_toml, "serde", file_path="Cargo.toml") == "1.0.210"
    assert extract_package_version(cargo_toml, "tokio", file_path="Cargo.toml") == "1.40"


def test_git_commit_anchor_and_nondestructive_git_hook(tmp_path):
    repo = tmp_path / "git_repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.local"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True, capture_output=True)

    app = repo / "app.py"
    app.write_text("def run():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "c1"], check=True, capture_output=True)
    sha1 = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

    # Pre-existing user hook content MUST be preserved!
    pre_hook = repo / ".git" / "hooks" / "post-checkout"
    pre_hook.write_text("#!/bin/sh\necho user-custom-hook\n", encoding="utf-8")

    db = repo / ".agentmem" / "memory.db"
    db.parent.mkdir(parents=True)
    res_hook = install_git_hooks(
        repo,
        db_path=db,
        user_id="dev",
        repo_id="demo",
        command=f"{sys.executable} -m agentmem_core.cli",
    )
    assert "post-checkout" in res_hook["hooks"]
    hook_text = pre_hook.read_text(encoding="utf-8")
    assert "echo user-custom-hook" in hook_text
    assert "verify-anchors" in hook_text

    eng = UnifiedMemoryEngine(db, profile="coding")
    try:
        anc = capture_anchor(repo, file_path="app.py", commit_sha=sha1, anchor_type="git_commit")
        assert anc.anchor_type == "git_commit"
        assert anc.commit_sha == sha1
        w = eng.ingest_rule(
            "/git/run.md",
            title="Git pinned rule",
            trigger_condition="Running app.py",
            action="Expect 1",
            user_id="dev",
            repo_id="demo",
            anchors=[anc],
            repo_root=repo,
        )
        # Before changing app.py -> fresh
        assert eng.verify_anchors(repo_root=repo, user_id="dev")["stale_count"] == 0
    finally:
        eng.close()

    # Modify app.py, commit on a new branch -> post-checkout hook auto-runs verify-anchors!
    subprocess.run(["git", "-C", str(repo), "checkout", "-b", "feat"], check=True, capture_output=True)
    app.write_text("def run():\n    return 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "c2"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-b", "feat-verify"], check=True, capture_output=True)

    eng2 = UnifiedMemoryEngine(db, profile="coding")
    try:
        meta = eng2.ledger.get_meta(w["fact_id"])
        assert meta["staleness_status"] == "stale"
        assert "git_commit_changed:app.py" in meta["stale_reason"]
    finally:
        eng2.close()


def test_post_tool_use_diff_binds_symbol_anchor_and_avoids_sibling_false_staleness(tmp_path):
    repo = tmp_path / "hook_repo"
    (repo / "src").mkdir(parents=True)
    f = repo / "src" / "math_ops.py"
    f.write_text(
        "def compute_tax(x: float) -> float:\n"
        "    return round(x * 0.1, 2)\n\n"
        "def unrelated_sum(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    eng = UnifiedMemoryEngine(tmp_path / "hook.db", profile="coding")
    try:
        handle_claude_code_hook(
            "PostToolUse",
            {
                "session_id": "s1",
                "tool_name": "Bash",
                "tool_input": {"command": "pytest tests/test_tax.py"},
                "tool_response": {"stderr": 'File "src/math_ops.py", line 2, in compute_tax\nAssertionError: precision mismatch', "exit_code": 1},
            },
            eng,
            user_id="dev",
            repo_id="shop",
            repo_root=repo,
        )
        edit_res = handle_claude_code_hook(
            "PostToolUse",
            {
                "session_id": "s1",
                "tool_name": "Edit",
                "tool_input": {
                    "file_path": str(f),
                    "old_string": "return round(x * 0.1, 2)",
                    "new_string": "return round(x * 0.1, 2)",
                },
                "tool_response": {"stdout": "edited", "exit_code": 0},
            },
            eng,
            user_id="dev",
            repo_id="shop",
            repo_root=repo,
        )
        assert edit_res["edited_symbols"] == ["compute_tax"]

        pass_res = handle_claude_code_hook(
            "PostToolUse",
            {
                "session_id": "s1",
                "tool_name": "Bash",
                "tool_input": {"command": "pytest tests/test_tax.py"},
                "tool_response": {"stdout": "1 passed", "exit_code": 0},
            },
            eng,
            user_id="dev",
            repo_id="shop",
            repo_root=repo,
        )
        assert pass_res["result"]["written"] is True
        anchors = pass_res["result"]["anchors"]
        assert any(a["anchor_type"] == "symbol" and a["symbol_name"] == "compute_tax" for a in anchors)
        # Must NOT also attach whole-file anchor for src/math_ops.py
        assert not any(a["anchor_type"] == "file" and a["file_path"] == "src/math_ops.py" for a in anchors)

        # Edit unrelated sibling function + comments -> MUST remain fresh!
        f.write_text(
            "# comment\n"
            "def compute_tax(x: float) -> float:\n"
            "    # inner comment\n"
            "    return round(x * 0.1, 2)\n\n"
            "def unrelated_sum(a: int, b: int) -> int:\n"
            "    return a + b + 100\n",
            encoding="utf-8",
        )
        chk = eng.verify_anchors(repo_root=repo, user_id="dev", agent_id="claude-code")
        assert chk["stale_count"] == 0
    finally:
        eng.close()


def test_leak_free_swe_context_stream_and_real_repo_eval(tmp_path):
    files, syms = extract_problem_hints("Fix overflow in `invoice_subtotal_cents` without mentioning path")
    assert files == []
    assert "invoice_subtotal_cents" in syms

    # Even when gold_files is NEVER mentioned in problem_statement, continual memory still recalls it!
    tasks = [
        SWECLTask(
            instance_id="r__1",
            repo="acme/pay",
            base_commit="aaa",
            problem_statement="Fix rounding error in invoice_subtotal_cents",
            gold_files=("pay/tax.py",),
            gold_fix_summary="Use Decimal ROUND_HALF_UP in invoice_subtotal_cents",
            order_index=1,
        ),
        SWECLTask(
            instance_id="r__2",
            repo="acme/pay",
            base_commit="bbb",
            problem_statement="Handle JPY zero-decimal rounding in invoice_subtotal_cents",
            gold_files=("pay/tax.py",),
            gold_fix_summary="Skip 2dp quantize for JPY",
            order_index=2,
        ),
    ]
    eng = UnifiedMemoryEngine(tmp_path / "swe.db", profile="coding")
    try:
        res = evaluate_swe_context_stream(tasks, engine=eng)
        assert res["oracle_leakage"] is False
        assert res["forward_transfer_hit_rate"] == 1.0
        assert res["implicit_path_hit_rate"] == 1.0
    finally:
        eng.close()

    # Full end-to-end real Git repo + multi-process Hook replay gate
    report = run_real_repo_eval()
    assert report["gate_status"] == "PASS"
    assert report["multiprocess_hook_reuse"] is True
    assert report["polyglot_false_staleness_rate"] == 0.0
    assert report["git_hook_true_drift_detection_rate"] == 1.0
