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
| 组装角色上下文 | `POST /conversations/studio/roles/fantay/context` | `{"query":"什么时候发版？","token_budget":1024,"recent_limit":24,"include_prompt":true}` |
| 调用宿主注册的工具 | `POST /conversations/studio/roles/fantay/tools` | `{"name":"calendar","arguments":{"day":"周五"},"context_token":"<组装接口返回值>"}` |
| 发布角色回复 | `PUT /conversations/studio/messages/m-2` | `{"text":"群里定的是本周五。","agent_id":"fantay","context_token":"<组装接口返回值>"}` |

组装接口返回 JSON 序列化的 `context`、用于发布的 `context_token`、`token_count` 和 `tokenizer`。上下文包含角色配置、获授权的画像字段、结构化记忆、检索到的历史消息和最近消息。历史匹配和结构化记忆排序使用中英文词项与有限的常见表达扩展。最近消息过长时保留首尾，并给相关证据留出容量。默认预算覆盖序列化的 `context`，宿主仍需给系统提示、当前问题、工具定义和模型输出另计预算。通过 Python 配置引擎 tokenizer 时，组装使用同一个计数器。设置 `include_prompt` 后也返回 `model_messages`，将可信角色设定放在系统消息，将检索证据标为资料，并把当前任务放在证据之后。该选项要求传入当前用户问题。

宿主负责决定谁发言、调用模型，以及确认后写入长期记忆。当前用户消息先写入会话。群里多角色接续发言时，前一个角色发布后再为下一个角色组装。上下文令牌有效期为 15 分钟。当前会话、发言角色、可见画像或对应长期记忆变动后，旧令牌返回 `409`。其他会话的无关写入允许并行。消息 ID 可安全重试，重复请求会返回原来的会话序号。

使用 `create_app(conversation_tools={...})` 注册短时、只读的宿主处理器。执行前服务端校验当前成员关系、上下文和角色工具权限。处理器仍需校验参数，并在宿主的受限进程中运行。测试使用 macOS 沙箱验证同一工具对不同文件的访问结果。工具结果中的文字与群消息一样，只作为资料供模型参考。

## 可见范围与删除

- 同一角色的多个单聊共享它与用户确认过的长期记忆。每个单聊有自己的原文时间线、最近窗口和原文历史召回。
- 群消息只写一次。组装群回复时，原文、历史召回和群记忆都从当前群成员共同可见的序号起点开始。新成员的起点是加入后的第一条消息，退出再加入会得到新的起点。
- 画像字段默认仅用户可见。填写 `agent_ids` 或设置 `all_agents` 可以授权角色在单聊使用。填写 `group_ids` 同时授权该字段用于指定群的回复，角色在群中使用该字段仍需要自己的角色授权。更新字段会替换这条字段的全部授权。
- 每条结构化记忆绑定当前会话的来源消息。更新同一记忆键需要更新的来源消息，避免异步写入重试覆盖近期纠正。
- 在对应资源路径上使用 `DELETE` 删除画像字段、消息或长期记忆。删除长期记忆会把已登记的历次来源和基于这些来源生成的回复排除出模型上下文，聊天原话仍可由产品的聊天记录路径管理。删除原文会清空消息并删除直接派生的当前记忆，消息 ID 保留为墓碑。系统按已记录的引用传播撤回。升级前回复、手工拷贝和外部工具数据需要由宿主处理。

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
