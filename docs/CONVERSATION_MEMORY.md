# 多角色会话记忆

`/v3/workspaces/{owner_id}` 提供角色、单聊、群聊和个人画像的持久化接口。一个工作区归一个用户所有。群由该用户和多个角色组成，每个角色在工作区内有独立 ID。

## 接入流程

服务端配置 `AGENTMEM_CORE_TENANT_TOKENS`。工作区凭证声明 `user_id`，用于管理角色、画像、成员、用户消息和已确认的记忆。角色凭证声明 `agent_id` 和 `workspace_only: true`，可组装或发布该角色的回复，并调用该角色获授权的工具。工作区限制会拒绝该凭证对旧记忆接口的调用。产品后端也可以使用工作区凭证代发角色消息。

```json
{
  "owner-token-example": {"user_id": "alice"},
  "fantay-token-example": {"user_id": "alice", "agent_id": "fantay", "workspace_only": true}
}
```

使用独立随机密钥替换示例中的键，通过 `Authorization: Bearer <token>` 请求。

以下路径都相对 `/v3/workspaces/{owner_id}`。

| 操作 | 方法和路径 | 请求体示例 |
| --- | --- | --- |
| 配置角色 | `PUT /roles/fantay` | `{"name":"Fantay","instructions":"用中文概括会议","tools":["calendar"]}` |
| 创建单聊 | `PUT /conversations/dm-fantay` | `{"kind":"private","agent_id":"fantay"}` |
| 创建群 | `PUT /conversations/studio` | `{"kind":"group"}` |
| 管理群成员 | `PUT /conversations/studio/members/fantay` | `{"present":true}` |
| 设置画像字段 | `PUT /profile/language` | `{"value":"中文","all_agents":true,"group_ids":["studio"]}` |
| 查看画像 | `GET /profile` | |
| 写入用户消息 | `PUT /conversations/studio/messages/m-1` | `{"text":"本周五发版"}` |
| 保存已确认的群记忆 | `PUT /conversations/studio/memories/release` | `{"value":"本周五发版","source_message_id":"m-1"}` |
| 组装角色上下文 | `POST /conversations/studio/roles/fantay/context` | `{"query":"什么时候发版？","token_budget":1024,"recent_limit":24,"include_prompt":true,"user_message_id":"m-1"}` |
| 调用宿主注册的工具 | `POST /conversations/studio/roles/fantay/tools` | `{"name":"calendar","arguments":{"day":"周五"},"context_token":"<组装接口返回值>"}` |
| 发布角色回复 | `PUT /conversations/studio/messages/m-2` | `{"text":"群里定的是本周五。","agent_id":"fantay","context_token":"<组装接口返回值>","source_refs":[["studio","m-1"]]}` |

组装接口返回 JSON 序列化的 `context`、用于发布的 `context_token`、`token_count` 和 `tokenizer`。上下文包含角色配置、获授权的画像字段、结构化记忆、检索到的历史消息和最近消息。历史匹配和结构化记忆排序使用中英文词项与有限的常见表达扩展。历史候选优先保留命中的用户原话，重复 Bot 发言合并。相关长记忆超出预算时保留首尾并标记 `truncated`。显式检索过滤未命中的结构化记忆，省略查询时使用该会话最近的可见用户原话。默认预算覆盖序列化的 `context`，宿主仍需给系统提示、当前问题、工具定义和模型输出另计预算。通过 Python 配置引擎 tokenizer 时，组装使用同一个计数器。设置 `include_prompt` 后也返回 `model_messages`，将可信角色设定放在系统消息，将检索证据标为资料。当前任务取自同一会话中已存、当前可见的用户消息。可以显式指定 `user_message_id`，省略时取最近一条可见用户消息。指定不可见或 Bot 消息时返回 `404`，未找到可用的用户消息时也返回 `404`。`query` 仅参与检索。

宿主负责决定谁发言、调用模型，以及确认后写入长期记忆。当前用户消息先写入会话。群里多角色接续发言时，前一个角色发布后再为下一个角色组装。上下文令牌有效期为 15 分钟。当前会话、发言角色、可见画像或对应长期记忆变动后，旧令牌返回 `409`。其他会话的无关写入允许并行。仍然可见的同一消息 ID 可以安全重试并返回原会话序号，已撤回的消息返回 `409`。发布 Bot 回复时，宿主可用 `source_refs` 提交实际使用的 `[会话 ID, 消息 ID]`。每个引用必须来自该次令牌，空数组表示没有使用消息来源。省略字段时按上下文中的消息来源保守追踪。

使用 `create_app(conversation_tools={...})` 注册短时、只读的宿主处理器。执行前服务端校验当前成员关系、上下文和角色工具权限。处理器仍需校验参数，并在宿主的受限进程中运行。测试使用 macOS 沙箱验证同一工具对不同文件的访问结果。工具结果中的文字与群消息一样，只作为资料供模型参考。

## 可见范围与删除

- 同一角色的多个单聊共享它与用户确认过的长期记忆。每个单聊有自己的原文时间线、最近窗口和原文历史召回。
- 群消息只写一次。组装群回复时，原文、历史召回和群记忆都从当前群成员共同可见的序号起点开始。新成员的起点是加入后的第一条消息，退出再加入会得到新的起点。
- 画像字段默认仅用户可见。填写 `agent_ids` 或设置 `all_agents` 可以授权角色在单聊使用。填写 `group_ids` 同时授权该字段用于指定群的回复，角色在群中使用该字段仍需要自己的角色授权。更新字段会替换这条字段的全部授权。
- 每条结构化记忆绑定当前会话的来源消息。更新同一记忆键需要更新的来源消息，避免异步写入重试覆盖近期纠正。当前值查询会抑制同一记忆键已替代的原话和包含旧标识符的 Bot 回复。比较历史版本时仍可查看原话。
- 在对应资源路径上使用 `DELETE` 删除画像字段、消息或长期记忆。删除长期记忆会从模型上下文隐藏该事实的历次原文及可识别的派生内容，保留原始消息和同源的独立确认事实。显式删除消息会清空消息并删除直接派生的当前记忆，消息 ID 保留为墓碑。系统按已登记引用传播撤回，并在原有权限范围内识别 Bot 回复中的逐字复述或精确标识符。画像撤权同样隐藏对应可见范围中的可识别复述。宿主需用实际引用追踪改写、复述及后续派生。旧客户端的整包引用可能扩大撤回范围，外部数据和未登记的语义改写仍依赖宿主清理。

首次使用这组接口时，会在引擎配置的 SQLite 或 PostgreSQL 数据库创建独立的 `chat_*` 表。既有记忆数据如需接入，由宿主按实际角色、会话和来源归属导入。


## 评估依据

按 LongMemEval 的方式分别检查证据送达和最终回答。用受限预算测试长消息，检查关键事实在组装和截断后还能被看到。按 Spotlighting 的来源区分原则标识群消息和历史资料，角色和工具授权由服务端执行。 [LongMemEval](https://arxiv.org/abs/2410.10813) · [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) · [Spotlighting](https://arxiv.org/abs/2403.14720)

### 针对报告的消融

在同一组 6 道中文问题上使用 Qwen2.5-3B-Instruct Q4_K_M、温度 0 和 seed 42。每道题依次交叉更换检索打包与提示，两组都省去工具声明。分别检查上下文是否包含目标证据，以及答案是否包含准确值。

| 检索打包 | 提示 | 证据送达 | 答对 |
| --- | --- | ---: | ---: |
| `27e5951` | 原宿主提示 | 4/6 | 4/6 |
| `27e5951` | 区分来源的提示 | 4/6 | 4/6 |
| 本版 | 原宿主提示 | 6/6 | 6/6 |
| 本版 | 区分来源的提示 | 6/6 | 6/6 |

新增命中来自晚班值守改写和长消息预算两题。本组没有测出提示文本独立提升准确率，提示边界也不能证明模型始终正确维持角色职责。

另用 500 条预设消息和 100 次跨会话交错发布验证草稿失效规则。旧版拒绝全部 100 次发布，本版接受全部 100 次。两版的本机内存 SQLite 组装中位数分别为 0.73 ms 和 2.53 ms，涉及检索、来源追踪与发布凭证的成本变化。该项只衡量本机合成负载下的冲突与组装时间。

## 可验证的工具决策

对发布审批等业务决定，宿主用 `create_app(conversation_tools={...})` 注册 `DecisionTool`。每个工具声明独立的记忆键、原文解析函数、只读核查处理器和理由词表。解析函数应只接受产品约定的明确用户声明。工具处理器收到服务端生成的 `ToolScope(owner_id, conversation_id, agent_id)` 和服务端选出的决策对象。宿主按这个身份选择外部账户或沙箱文件。需要身份的普通只读工具可注册为 `ScopedTool`。

例如 `lookup_review` 的记忆键使用「当前变更单」，解析器只接受「当前所需变更单：REV-141。」这样的格式。核查处理器可返回 `DecisionResult(Decision.ALLOW, "DUAL_REVIEW")`，理由词表把 `DUAL_REVIEW` 映射到「双人复核通过」。查不到记录时返回 `None`。

所有路径相对 `/v3/workspaces/{owner_id}/conversations/{conversation_id}`。

| 操作 | 请求 | 请求体 |
| --- | --- | --- |
| 创建权限绑定 | 工作区凭证 `PUT /roles/{agent_id}/decision-policy` | `{"tool_name":"lookup_review"}` |
| 读取当前上下文 | `POST /roles/{agent_id}/context` | `{"query":"当前发布核查"}` |
| 确认一条原文证据 | `POST /roles/{agent_id}/decision-evidence` | `{"context_token":"<上下文令牌>","source_message_id":"m-1"}` |
| 核查并发布 | `PUT /roles/{agent_id}/decisions/{message_id}` | `{"context_token":"<刷新后的上下文令牌>"}` |

角色必须具备对应的工具配置。决策工具走核查并发布接口。绑定后的会话角色，以及仍配置有决策工具的角色，不能通过普通消息接口发角色自由文本。其中的用户消息和其他普通角色的消息仍按会话权限管理。工作区所有者可以变更绑定，变更会使当前会话的旧令牌失效。

模型可以提名 `source_message_id` 和可选的 `proposed_value`。服务端确认这条原话处于令牌所引用的范围、来自用户、值与产品解析规则吻合。对已注册决策记忆键，直接走长期记忆写入接口也执行同样的原文验证。录入新记忆后刷新上下文再核查。同一个角色在不同单聊确认的记忆可复用，群聊只在当前群共同可见的范围内使用。发现更新的明确用户声明还未确认时返回 `WAIT`。缺少已确认对象、工具查无记录也返回 `WAIT`，理由码分别标识原因。

核查并发布接口凭真实工具结果生成固定字段 `outcome.decision`、`outcome.subject`、`outcome.reason_code` 和 `outcome.reason`。同一个已成功提交的消息 ID 重试会返回原结果。处理器应保持只读，以便数据库事务失败后的重试可以安全重做查询。原文或记忆撤回后，其决策派生消息退出模型上下文。最近消息和历史中带有服务端 `decision_tool` 标记的条目才是决策记录，业务界面可以据此区分同样写成 JSON 的普通聊天文本。需要执行后续外部操作时，以业务系统自身的授权和幂等规则为准。

上一轮报告中的八个场景已作为独立的规则回归覆盖。核查与发布阶段不向模型请求决策，模型采集、表达和受限业务执行可以分别验收。
