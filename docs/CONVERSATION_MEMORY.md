# 多角色会话记忆

`/v3/workspaces/{owner_id}` 提供角色、单聊、群聊和个人画像的持久化接口。一个工作区归一个用户所有。群由该用户和多个角色组成，每个角色在工作区内有独立 ID。

## 接入流程

服务端配置 `AGENTMEM_CORE_TENANT_TOKENS`。工作区凭证声明 `user_id`，用于管理角色、画像、成员、用户消息和已确认的记忆。角色凭证再声明 `agent_id`，只用于组装该角色的上下文和发布该角色的回复。产品后端也可以使用工作区凭证代发角色消息。

```json
{
  "owner-token-example": {"user_id": "alice"},
  "fantay-token-example": {"user_id": "alice", "agent_id": "fantay"}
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
| 组装角色上下文 | `POST /conversations/studio/roles/fantay/context` | `{"query":"什么时候发版？","token_budget":1024,"recent_limit":24}` |
| 发布角色回复 | `PUT /conversations/studio/messages/m-2` | `{"text":"群里定的是本周五。","agent_id":"fantay","context_token":"<组装接口返回值>"}` |

组装接口返回 JSON 序列化的 `context`、用于发布的 `context_token`、`token_count` 和 `tokenizer`。上下文包含角色配置、获授权的画像字段、结构化记忆、检索到的历史消息和最近消息。历史匹配和结构化记忆排序使用中英文词项。预算按整个上下文计算，默认使用引擎的估算器。通过 Python 配置引擎 tokenizer 时，组装使用同一个计数器。

宿主负责将角色配置和对话资料分别传给模型、决定谁发言、执行已授权的工具，以及确认后写入长期记忆。当前用户消息先写入会话。群里多角色接续发言时，前一个角色发布后再为下一个角色组装。成员、画像、记忆或消息变动会使已签发的上下文令牌失效，服务端返回 `409`，宿主可以重新取上下文和生成回复。消息 ID 可安全重试，重复请求会返回原来的会话序号。

## 可见范围与删除

- 同一角色的多个单聊共享它与用户确认过的长期记忆。每个单聊有自己的原文时间线、最近窗口和原文历史召回。
- 群消息只写一次。组装群回复时，原文、历史召回和群记忆都从当前群成员共同可见的序号起点开始。新成员的起点是加入后的第一条消息，退出再加入会得到新的起点。
- 画像字段默认仅用户可见。填写 `agent_ids` 或设置 `all_agents` 可以授权角色在单聊使用。填写 `group_ids` 同时授权该字段用于指定群的回复，角色在群中使用该字段仍需要自己的角色授权。更新字段会替换这条字段的全部授权。
- 每条结构化记忆绑定当前会话的来源消息。更新同一记忆键需要更新的来源消息，避免异步写入重试覆盖近期纠正。
- 在对应资源路径上使用 `DELETE` 删除画像字段、消息或长期记忆。删除原文同时删除由它派生的当前记忆。删除后的消息 ID 保留为墓碑，以防重试恢复已删除内容。

首次使用这组接口时，会在引擎配置的 SQLite 或 PostgreSQL 数据库创建独立的 `chat_*` 表。既有记忆数据如需接入，由宿主按实际角色、会话和来源归属导入。
