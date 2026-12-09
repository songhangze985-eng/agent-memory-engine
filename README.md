# `agentmem-core` — 通用 Agent 记忆核心（一个核心 + 声明式 Profiles + 通用宿主）

`agentmem-core`（Python 导入 `agentmem_core`，兼容旧名 `memengine`）是一个面向 **LLM 长期对话** 与 **Coding Agent** 的**通用单核双时态记忆引擎**（`UnifiedMemoryEngine`）。

构建个人 Agent 产品可使用 [多角色会话记忆 API](docs/CONVERSATION_MEMORY.md)，支持角色私聊、群共享记忆、字段级画像授权与上下文预算。

通用记忆接口使用**统一核心与事实层**，零 `if profile == ...` 分支：对话记忆（`conversational`）、编程记忆（`coding`）与项目混合记忆（`hybrid`）完全通过声明式 YAML 配置（[profiles/](profiles/)）和分层作用域链（`ScopeChain`）驱动，并通过标准 **MCP stdio 服务**与原生宿主适配器支持 **Claude Code (`cc`)、OpenAI Codex CLI (`codex`)、OpenCode** 及任意 MCP/HTTP/CLI 客户端。

> **包名与 API 迁移说明**：为解决历史包名 `memengine` 与 WWW'25 `MemEngine` 重名问题，发行包已正式更名为 `agentmem-core`（导入 `agentmem_core`，CLI `agentmem-core` / `agentmem`，环境变量 `AGENTMEM_CORE_*`）。旧导入 `memengine` 及旧 HTTP 路由 `/v1/*`、`/v2/vfs/*` 均通过透明 shim 转发到单一 `UnifiedMemoryEngine`（返回 `Deprecation: true` 与 `Sunset: 2027-06-01`），详见文末迁移时间表与 [docs/RENAME_PLAN.md](docs/RENAME_PLAN.md)。

---

## 一、核心评测与实测结论（QA 准确率优先，零加权综合分）

> **评测协议与口径声明（G1 & G5）**：
> 1. **无加权综合分**：永久移除历史加权综合分；自建技术专项（`eval/gates/`）已饱和在 100%，**仅作 PASS/FAIL 回归门禁**，绝不计分或对外宣称成绩。
> 2. **冻结评测协议**：所有对话评测参数冻结于 [eval/protocol.yaml](eval/protocol.yaml)（`protocol_version=1.0.0`），强制记录 `extractor_model`、`reader_model`、`judge`、`judge_prompt_version`、`embedder`、`reranker`、`top_k`、`token_budget`、`seeds`、`split`（`dev`/`test` 严格隔离，防过拟合）、`dataset_sha256`、`protocol_sha256`、`commit_hash`。
> 3. **同口径外部参照线声明**：
>    - Hindsight 20B 开源模型口径：LongMemEval `83.6%`、LoCoMo `83.2%`；
>    - Hindsight Gemini-3 Pro 口径：LongMemEval `91.4%`（与 20B 口径不同）；
>    - Hindsight 预印本最高 LoCoMo 口径：`89.61%`（与 20B 口径不同）。
>    - 下表当前运行于**本机离线确定性 CI 轨**（`DeterministicReader` + `deterministic-v1`，零外部 API Key），**严禁与上述在线大模型成绩混比**；接入 20B 开源模型或前沿模型 API 后，用同一 [eval/protocol.yaml](eval/protocol.yaml) 一键出同口径榜单。

### 1. 对话场景：Raw-First 6 表核心 — 步骤 A 冻结协议三臂基线（`dev` 切分，3 seeds `[42, 137, 2026]`）

对比三条臂：① `full_context`（全上下文无记忆）、② `turn_rrf`（纯 turn 级 BM25+稠密 RRF 地板）、③ `unified`（Raw-First 6 表统一单核 `conversational` profile），完整报告见 [eval/results/step_a_3arm_dev_baseline.md](eval/results/step_a_3arm_dev_baseline.md)：

| 基准 (`split=dev`) | 对照臂 | Seeds | 离线 QA 均值 | Seed 区间 (Min–Max) | Turn R@10 | 平均注入 Token | P95 延迟 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `LongMemEval-S` (n=40/seed) | `full_context` | `[42,137,2026]` | **30.83%** | 25.00%–40.00% | 1.01% | 126,895.0 | 409.49 ms |
| `LongMemEval-S` (n=40/seed) | `turn_rrf`（地板） | `[42,137,2026]` | **35.83%** | 32.50%–40.00% | 79.17% | 1,651.4 | 3.42 ms |
| `LongMemEval-S` (n=40/seed) | **`unified` (Raw-First 6 表)** | `[42,137,2026]` | **39.17%** *(+8.34pp)* | 35.00%–42.50% | **80.05%** *(+7.39pp)* | 1,933.9 | **78.71 ms** *(-61%)* |
| `LoCoMo` (n=80/seed) | `full_context` | `[42,137,2026]` | **5.00%** | 2.50%–7.50% | 2.86% | 25,048.0 | 81.34 ms |
| `LoCoMo` (n=80/seed) | `turn_rrf`（地板） | `[42,137,2026]` | **9.17%** | 6.25%–12.50% | 38.26% | 384.6 | 0.91 ms |
| `LoCoMo` (n=80/seed) | **`unified` (Raw-First 6 表)** | `[42,137,2026]` | **14.58%** *(+1.66pp)* | 12.50%–16.25% | **46.19%** | 1,685.4 | **20.69 ms** *(-75%)* |

- **Raw-First 500 题本地全量缓存基准**（`LongMemEval-S` 100q + `LoCoMo` 200q + `MemBench` 200q，`seed=42`，`--consolidate`，详见 [eval/results/raw_first_500q_report.md](eval/results/raw_first_500q_report.md)）：
  - `LongMemEval-S` (100q)：离线 QA **`37.00%`**（较改造前 `31.00%` 提升 `+6.00 pp`）、Turn R@10 **`74.59%`**、MRR **`0.5874`**（改造前 `0.4893`），`extraction_miss = 0.00%`、`assembly_truncation = 0.00%`。
  - `LoCoMo` (200q)：离线 QA **`9.50%`**、Turn R@10 **`51.88%`**、MRR **`0.4571`**。
  - `MemBench` (200q)：离线 MCQ QA **`54.00%`**（改造前 `53.00%`）、Turn R@10 **`75.86%`**、MRR **`0.6944`**。
- **写入层 Raw-First 瘦身与 Phase 1–4 工程收敛实测**：
  - 1,000 条对话写入耗时从 `10.441 s` 降至 **`0.678 s`**（**`15.4×` 提速**，`1,474.3 turns/s`，`0.678 ms/turn`），热路径 `.jsonl.gz` 写入数为 `0`（改由 `archive_cold()` 按需冷归档）。
  - SQLite 与 PostgreSQL 统一收敛至**精确 6 张核心表 + 1 张系统运行态表（`raw-first-6+1-tables`，`PRAGMA user_version = 2`）**；彻底物理删除全部历史 v1 27 表存储层与失效模块（`storage/{sqlite,lance,chronicle,workspace}.py`、`consolidator.py`、`notebook.py`、`prompts/notebook_layout.txt`、`anchors.py`、`distance.py`、`zaxis.py`、`timeline.py`、`vfs/{store,engine,index}.py`），并提供无损幂等迁移工具 `agentmem-core migrate-v1 <old.db> <new.db>`。
  - **Phase 1–4 核心增强**：多宿主跨 Agent 共享默认对齐 + `--isolate-host` 隔离与首次共享授权、默认高置信度敏感凭据脱敏（`redact_secrets=True`）、本机离线 ONNX 语义向量（`fastembed` / `BAAI/bge-small-en-v1.5`）+ 真 LanceDB ANN 侧车索引 + G4 预算内复杂度门控 LLM Planner、零依赖多语言（Python/JS/TS/Go/Rust/Java）C1 AST/花括号作用域符号锚点 + lockfile/`git_commit` 锚点 + Git Hooks 自动漂移核验，以及 HTTP 服务非阻塞 LLM 锁（`ReleasableRLock` 在远程 LLM I/O 期间释放锁，不阻塞 `/health` 与 `/v2/memory/ambient`）。

### 2. Coding 场景：步骤 C 经验复用、陈旧防误导与误注入评测（G2）

30 对经验复用任务（版本差异 / 项目约定 / 环境报错各 10 对，任务 A 经 C2 `fail_to_pass` 自动捕获并挂 C1 代码锚点，任务 B 经 C3 零 LLM `ambient_context` 召回）+ 10 个代码/依赖变更陈旧陷阱 + 10 个无关干扰项，完整报告见 [eval/results/step_c_coding_eval_report.md](eval/results/step_c_coding_eval_report.md)：

| 指标 | 无记忆 (`no_memory`) | 有记忆 (`coding` profile) | 变化 / 验收判据 |
| :--- | ---: | ---: | :--- |
| 任务 B 成功率（30 对） | 60.00% | **100.00%** | **`+40.00 pp`**（三类坑均 100%） |
| 平均步数 / 任务 | 4.40 | **1.00** | **`-77.3%`** |
| 平均 Token / 任务 | 2,391.7 | **605.7** | **`-74.7%`** |
| 经验自动捕获与修复召回率 | — | **100.00%** (30/30) | C2 自动抽取 + C3 召回 |
| 无关任务误注入率（10 干扰项） | — | **0.00%** (0/10) | 判据 `<= 5%` |
| 代码/版本漂移检测率（10 陷阱） | — | **100.00%** (10/10) | C1 锚点自动标 `stale` |
| 陈旧规则误导率（10 陷阱） | — | **0.00%** (0/10) | `stale_policy=exclude` 零误导 |
| Ambient 路径延迟 / LLM 调用 | — | **P95 3.206 ms / 0 LLM** | 满足 G4 硬约束 |

### 3. 性能、混合场景与回归门禁（G3 / G4 / 步骤 D）

| 验证项 | 规模与内容 | 实测结果 | 证据报告 / 测试 |
| :--- | :--- | :--- | :--- |
| **Raw-First 写入吞吐** | 1,000 条对话（含标识符/8 类版本/实体键/统一 FTS5/向量） | **`0.678 s`**（`1,474.3 turns/s`，`0.678 ms/turn`，较改造前 `10.441 s` **15.4× 提速**）· 精确 **6+1 表** | [test_raw_first_6tables.py](tests/test_raw_first_6tables.py) |
| **C3 Ambient 压测 (G4)** | 1,000 条规则/锚点 × 240 次混合查询（挂毒丸 LLM） | **0 LLM 调用** · **P50 2.329 ms / P95 5.516 ms / P99 5.898 ms** · 锚点召回 100% · 陈旧泄漏 0% · 误注入 0% | [c3_ambient_perf_report.md](eval/results/c3_ambient_perf_report.md) |
| **多语言真仓与无泄漏 SWE 流评测** | 多进程 Hook 复用 + 5 语言 AST 锚点 + Git Hook 漂移 + 无泄漏 SWE-ContextBench 流 | **PASS**（误判陈旧 `0.0%`、真漂移检出 `100%`、隐式路径命中 `100%`、`oracle_leakage=false`、Ambient 均值 `2.22 ms`） | `python3 -m eval.coding.real_repo_eval` |
| **步骤 D 混合场景 (RealMem)** | 2 项目多会话演进：跨对话/coding 用户偏好共享、项目规则覆盖用户偏好、跨仓库隔离、中期升级陈旧剔除、双 profile 并行挂载 | **8/8 PASS (100%)** | [step_d_hybrid_realmem_report.md](eval/results/step_d_hybrid_realmem_report.md) |
| **G3 架构通用契约 & Phase 4 验收** | AST 扫描 `agentmem_core/core/` 零 `if profile` 分支；6+1 表 SQLite/PG 契约；v1 27 表物理清除；`migrate-v1` 幂等迁移；HTTP 非阻塞 LLM 锁 | **PASS**（核心 0 分支，6+1 表，全量 `255 passed`） | [test_universal_profiles_and_scopes.py](tests/test_universal_profiles_and_scopes.py), [test_phase4_v1_removal_and_pg.py](tests/test_phase4_v1_removal_and_pg.py) |
| **自建专项门禁** | 精确标识符 120 题 + 版本号 80 题 + 日历 60 题 + 抗压长程 (100K) | **4/4 PASS（不计综合分，`stress_avg_tokens=120.4`，`long_horizon_passed=True`）** | `python3 -m eval.gates.run_gates` |

---

## 二、架构总览：Raw-First 6 表通用核心 + 声明式 Profiles + 通用宿主

```mermaid
flowchart TB
  Hosts["通用 Agent 宿主层 · agentmem_core/hosts/ & adapters/<br/>Claude Code (cc) Hooks+MCP · OpenAI Codex CLI MCP+Notify · OpenCode · MCP stdio · FastAPI (/v2/memory/*) · CLI<br/>弃用兼容 shim：/v1/* 与 /v2/vfs/* 均转发至单一核心"]

  Profiles["声明式 Profile 配置（零核心分支）· profiles/*.yaml<br/>conversational.yaml · coding.yaml · hybrid.yaml · 自定义 YAML/JSON<br/>ScopeChain：session > repo > project > user > global"]

  subgraph Core["UnifiedMemoryEngine Raw-First 通用单核（agentmem_core/core/）"]
    Ingest["1. Raw-First 写入与信号抽取 · ingest.py + signals.py + supersede.py<br/>• 对话轨道 ingest_turn()：原话直落（0 LLM，<1ms/turn）· O(1) 幂等/哈希去重 · 槽位 supersede<br/>• 规则轨道 ingest_rule()：三问门控 · 乐观锁(409) · 内联快照回滚 · C1 代码锚点<br/>• 信号轨道 ingest_event()：fail→pass / 用户纠正 / 文件漂移 + G4 写入上限"]

    subgraph Storage["2. 极简 6+1 表单一存储核心 · storage/raw_first.py & postgres.py（27 表 → 6+1 表）"]
      T1[("1. raw_turns<br/>原话直存 + 槽位 supersede<br/>默认敏感信息脱敏 + archive_cold()")]
      T2[("2. memory_rules<br/>规则 / 反思 belief<br/>+ 内联 status='snapshot' 回滚")]
      T3[("3. memory_fts & 4. memory_vectors<br/>统一 FTS5 / PG GIN 词法索引<br/>+ ONNX BGE / LanceDB ANN 向量")]
      T4[("5. exact_identifiers & 6. fact_code_anchors<br/>精确代码符号 / 8 类版本精度 / 实体键<br/>+ 5 语言 AST / lockfile / git_commit 锚点")]
      T7[("7. runtime_state（系统态表）<br/>TaskWorkspace / tool_calls / core_profile<br/>宿主共享授权与写入配额")]
    end

    Hot["3a. Ambient 热路径（G4：0 LLM，P95 ~5.5ms）· ambient.py<br/>代码锚点 O(log N) + 精确标识/版本 + 统一 FTS5 + ScopeChain 覆盖 + stale 剔除"]
    Deep["3b. Question 深度路径（G4：≤2 LLM）· plan.py + recall.py + assemble.py + answer.py<br/>raw_turns 一等混合 RRF + 规则/belief 融合 + 图枚举覆盖打包 + 确定性计算 + 核验作答"]
    Views["4. 派生视图与整理 · views/ + dreaming.py<br/>VFSView(目录大纲/GUIDE 合并/回滚) · ProfileView · 反思 belief 做梦"]

    Ingest --> T1
    Ingest --> T2
    T1 --> T3
    T2 --> T3
    T1 --> T4
    T2 --> T4
    Storage --> Views
    Storage --> Hot
    Storage --> Deep
  end

  Contrib["非核心外挂扩展 · agentmem_core/contrib/<br/>QdrantL2Index · S3TranscriptStore"]

  Hosts --> Profiles --> Core
  Storage -.-> Contrib
```

### 后端收口策略

- **默认核心后端**：`SQLite WAL + FTS5`（内置零依赖）与 `LanceDB`（嵌入式零拷贝 ANN，可选 `[lance]`）。
- **唯一横向扩展档**：`PostgreSQL 16+`（`pgvector` / `vchordrq` + `tsvector`，可选 `[postgres]`）。
- **移出核心**：Qdrant（`agentmem_core/contrib/qdrant.py`）与 S3 冷存（`agentmem_core/contrib/s3_transcripts.py`）作为非核心 contrib 扩展，核心对其零依赖。

---

## 三、快速开始与通用宿主接入（保留 Claude Code `cc`、Codex、OpenCode、MCP）

### 1. 安装

```bash
pip install -e ".[dev]"       # 核心（Python 3.10+、NumPy、SQLite WAL/FTS5、MCP stdio、CC/Codex 宿主）
pip install -e ".[lance]"     # + 嵌入式 LanceDB
pip install -e ".[postgres]"  # + PostgreSQL 16+ 横向扩展
pip install -e ".[server]"    # + FastAPI HTTP 服务
pip install -e ".[all]"       # 全部可选依赖
```

### 2. 一键接入通用 Coding Agent 宿主（MCP + Hooks）

```bash
# Claude Code (cc)：自动写入 .mcp.json + .claude/settings.local.json (UserPromptSubmit / PostToolUse / Stop)
agentmem-core host install cc --repo-root /path/to/your/repo --user-id alice

# OpenAI Codex CLI (codex)：自动写入 .codex/config.toml [mcp_servers.agentmem] 并输出 AGENTS.md 片段
agentmem-core host install codex --repo-root /path/to/your/repo --user-id alice

# OpenCode：自动写入 opencode.json
agentmem-core host install opencode --repo-root /path/to/your/repo --user-id alice

# 安装 Git post-checkout / post-merge 钩子：切分支或拉代码后自动核验 C1 锚点并标 stale
agentmem-core host install-git-hooks --repo-root /path/to/your/repo --user-id alice

# 旧版 v1（27 表）SQLite 数据库无损幂等迁移至 6+1 Raw-First 统一库
agentmem-core migrate-v1 /path/to/legacy_v1.db /path/to/unified_v2.db

# 任意标准 MCP 客户端直接启动 stdio MCP Server
agentmem-core --db-url /path/to/memory.db mcp-serve --profile coding --repo-id my-repo --repo-root /path/to/your/repo
```

### 3. 单核同时挂载对话 + Coding 双 Profile（Python SDK）

```python
from agentmem_core import AgentEvent, UnifiedMemoryEngine

engine = UnifiedMemoryEngine("memory.db")

# 同一核心同时挂载 conversational 与 coding 两个声明式 profile，写入与检索互不干扰
chat = engine.bind_profile("conversational", user_id="alice", session_id="chat-1")
coder = engine.bind_profile("coding", user_id="alice", repo_id="payments", project_id="billing", session_id="code-1")

# 1) 用户全局偏好在对话与 coding 间共享
chat.ingest_turn("I prefer concise bullet answers and pytest.", scope_key="user:alice")

# 2) 项目/仓库规则优先覆盖用户全局偏好，且挂代码锚点防止代码变更后误导
coder.ingest_rule(
    "/prefs/test_runner.md",
    title="Payments Test Runner",
    trigger_condition="Running unit tests in payments",
    action="Run `uv run pytest -m unit`",
    verification_result="All unit tests green",
    override_key="test_runner",
    anchors=["pyproject.toml"],
    repo_root=".",
)

# 3) 失败转成功事件自动抽取规则 + 锚点（受 G4 写入成本上限约束）
coder.ingest_event(AgentEvent(event_type="test_result", command="pytest", exit_code=1, text="OperationalError: database is locked", file_paths=("src/db.py",)))
coder.ingest_event(AgentEvent(event_type="file_edit", text="Enable WAL + busy_timeout=5000", file_paths=("src/db.py",)))
coder.ingest_event(AgentEvent(event_type="test_result", command="uv run pytest", exit_code=0, text="passed", file_paths=("src/db.py",)))

# 4) C3 零 LLM 毫秒级 ambient 上下文注入（P95 < 5ms，llm_calls == 0）
amb = coder.ambient_context("database is locked", active_files=["src/db.py"])
assert amb["llm_calls"] == 0

# 5) 代码变更后自动将漂移规则标记为 stale（coding profile 默认排除陈旧规则）
coder.verify_anchors(repo_root=".")
```

---

## 四、可复现评测与三层 CI 命令

### 三层 CI 架构（`.github/workflows/`）

- **PR 快速门禁**（[ci.yml](.github/workflows/ci.yml)）：全量单测、G3 双 profile 契约与零分支校验、精确标识符/版本/日历/抗压门禁、Step C 编码复用门禁、Step D 混合场景门禁。
- **每晚中等规模评测**（[eval-nightly.yml](.github/workflows/eval-nightly.yml)）：含长程 100K 门禁、C3 1,000 事实 Ambient P95 压测、Step C 与 Step D 完整报告产物上传。
- **每周 / 发版全量评测**（[eval-weekly.yml](.github/workflows/eval-weekly.yml)）：支持通过 `workflow_dispatch` 传入真实 `llm_model`（如 20B 开源模型或前沿模型）、`extractor_model`、`judge_model` 在冻结 [eval/protocol.yaml](eval/protocol.yaml) 上执行多 seed 评测。

### 本地一键运行命令

```bash
# 1. 全量单测 + 契约测试 + C1/C2/C3 + MCP/CC/Codex 宿主测试
python3 -m pytest -q

# 2. 确定性 PASS/FAIL 回归门禁
python3 -m eval.gates.run_gates

# 3. C3 零 LLM Ambient 毫秒级压测
python3 -m eval.ambient_perf_bench --facts 1000 --queries 240

# 4. 步骤 C Coding 经验复用 / 陈旧陷阱 / 误注入评测
python3 -m eval.coding.run_coding_eval

# 5. 步骤 D 混合场景 (RealMem-style) 评测
python3 -m eval.hybrid.realmem_eval

# 6. 步骤 A 冻结协议三臂基线（dev 切分 3 seeds；接入真实 LLM/Judge 只需追加 --llm-model / --extractor-model / --judge-model）
python3 -m eval.qa.run_qa \
  --protocol eval/protocol.yaml \
  --engines full_context turn_rrf unified \
  --benchmarks longmemeval locomo \
  --split dev --seeds 42 137 2026 \
  --out eval/results/step_a_3arm_dev_baseline.json
```

---

## 五、迁移指南与弃用时间表

| 遗留接口 / 名称 | 推荐替代 | 当前状态 | 计划移除时间 |
| :--- | :--- | :--- | :--- |
| `import memengine` / `memengine` CLI / `MEMENGINE_*` | `import agentmem_core` / `agentmem-core` CLI / `AGENTMEM_CORE_*` | 兼容 shim（发出 `DeprecationWarning`） | `v1.0.0` |
| HTTP `/v1/*` | HTTP `/v2/memory/*`（由 `UnifiedToolRegistry` 统一派生） | 转发至 `UnifiedMemoryEngine`，带 `Deprecation: true` 与 `Sunset` 头 | `2027-06-01` |
| HTTP `/v2/vfs/*` | HTTP `/v2/memory/*` + `profile="coding"` | 默认转发至 `UnifiedMemoryEngine.vfs`（零独立 `vfs_nodes` 表） | `2027-06-01` |
| `enable_bipolar=True` / `enable_recency_rerank=True` | 默认均已关闭（经 M5 消融证实关闭后 QA 零下降、MRR 上升） | 仅保留为显式可选 feature flag | `v1.0.0` 评估清理 |
