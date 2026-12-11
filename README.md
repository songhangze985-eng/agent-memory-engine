# `agentmem-core`

Unified bi-temporal agent memory engine (`UnifiedMemoryEngine`, legacy alias `memengine`) with declarative YAML profiles (`profiles/*.yaml`), MCP/HTTP/CLI/coding-host adapters (`cc`, `codex`, `opencode`), and an isolated multi-role workspace API (`/v3/workspaces/{owner_id}`).

## Install
```bash
pip install -e ".[dev,server]"   # add .[lance], .[postgres], .[onnx], or .[all] as needed
```

## Verify
```bash
python3 scripts/lint_repo_invariants.py --check-docs
python3 -m pytest -q
python3 -m eval.gates.run_gates --skip-long-horizon
```

## Entry Points
- **Unified Core**: `UnifiedMemoryEngine("memory.db")` — 6 core tables + `runtime_state` on SQLite WAL/FTS5 (+ optional LanceDB ANN) or PostgreSQL 16+.
- **Coding Hosts**: `agentmem-core host install {cc,codex,opencode} --repo-root .` and `agentmem-core host install-git-hooks --repo-root .`.
- **Workspace API**: `/v3/workspaces/{owner_id}` (`agentmem_core/adapters/conversations.py`, requires `AGENTMEM_CORE_TENANT_TOKENS`).
- **Migration & Deprecation**: `agentmem-core migrate-v1 <legacy.db> <unified.db>`; legacy `memengine` imports and `/v1/*` + `/v2/vfs/*` shims forward to `UnifiedMemoryEngine` (`Sunset: 2027-06-01`).
- **Evaluation Protocol**: Frozen in [eval/protocol.yaml](eval/protocol.yaml) (offline `MockLLMClient` CI runs are regression-only and must never be compared against live-LLM published leaderboards).
