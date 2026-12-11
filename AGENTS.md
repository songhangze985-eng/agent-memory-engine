# Repo Agent Guide

## Verification (run before finishing)
```bash
python3 scripts/lint_repo_invariants.py --check-docs
python3 -m pytest -q
python3 -m eval.gates.run_gates --skip-long-horizon
```

## Non-Automated Judgment Calls
- Express profile differences in declarative `profiles/*.yaml`, never as conditionals in `agentmem_core/core/`.
- Keep unified core storage strictly on the 6+1 tables (`runtime_state` via `store.get_runtime_state`/`list_runtime_state` for operational metadata, never raw SQL outside `storage/`) and workspace memory strictly on `chat_*` tables; keep SQL portable across SQLite and PostgreSQL.
- Never compare offline `MockLLMClient` scores against live-LLM published leaderboards; convert recurring defects into executable tests or `scripts/lint_repo_invariants.py` rules rather than prose.
