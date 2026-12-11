"""Persistent role, profile, and conversation memory for the product API."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import re
from secrets import token_hex
import time

from agentmem_core.conversation_decisions import DecisionTool, ScopedTool, ToolScope
from agentmem_core.conversation_retrieval import canonical_json, lexical_score, pack_context, search_terms
from agentmem_core.conversation_runtime import model_messages
from agentmem_core.identifiers import compares_versions, extract_identifiers
from agentmem_core.storage.postgres import PostgresStore
from agentmem_core.textutil import resolve_token_counter, tokenize_for_fts


_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_workspaces (
    owner_id TEXT PRIMARY KEY,
    revision BIGINT NOT NULL DEFAULT 0,
    context_nonce TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_roles (
    owner_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    name TEXT NOT NULL,
    instructions TEXT NOT NULL,
    tools_json TEXT NOT NULL,
    PRIMARY KEY (owner_id, agent_id)
);
CREATE TABLE IF NOT EXISTS chat_profiles (
    owner_id TEXT NOT NULL,
    field_key TEXT NOT NULL,
    value TEXT NOT NULL,
    all_agents INTEGER NOT NULL,
    agents_json TEXT NOT NULL,
    groups_json TEXT NOT NULL,
    PRIMARY KEY (owner_id, field_key)
);
CREATE TABLE IF NOT EXISTS chat_conversations (
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('private', 'group')),
    agent_id TEXT,
    last_seq BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY (owner_id, conversation_id),
    CHECK ((kind = 'private' AND agent_id IS NOT NULL) OR (kind = 'group' AND agent_id IS NULL))
);
CREATE TABLE IF NOT EXISTS chat_members (
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    first_seq BIGINT NOT NULL,
    PRIMARY KEY (owner_id, conversation_id, agent_id)
);
CREATE TABLE IF NOT EXISTS chat_messages (
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    seq BIGINT NOT NULL,
    revision BIGINT NOT NULL,
    agent_id TEXT,
    body TEXT NOT NULL,
    search_text TEXT NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (owner_id, conversation_id, message_id),
    UNIQUE (owner_id, conversation_id, seq)
);
CREATE TABLE IF NOT EXISTS chat_memories (
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    value TEXT NOT NULL,
    search_text TEXT NOT NULL,
    source_conversation_id TEXT NOT NULL,
    source_message_id TEXT NOT NULL,
    source_seq BIGINT NOT NULL,
    revision BIGINT NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (owner_id, kind, scope_id, memory_key)
);

CREATE TABLE IF NOT EXISTS chat_context_versions (
    owner_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    record_id TEXT NOT NULL,
    revision BIGINT NOT NULL,
    PRIMARY KEY (owner_id, namespace, record_id)
);
CREATE TABLE IF NOT EXISTS chat_context_receipts (
    token TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    version TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    expires_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_receipt_expiry ON chat_context_receipts (owner_id, expires_at);
CREATE TABLE IF NOT EXISTS chat_memory_sources (
    owner_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    PRIMARY KEY (owner_id, kind, scope_id, memory_key, conversation_id, message_id)
);
CREATE TABLE IF NOT EXISTS chat_reply_sources (
    owner_id TEXT NOT NULL,
    source_conversation_id TEXT NOT NULL,
    source_message_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    PRIMARY KEY (owner_id, source_conversation_id, source_message_id, conversation_id, message_id)
);
CREATE TABLE IF NOT EXISTS chat_context_exclusions (
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    PRIMARY KEY (owner_id, conversation_id, message_id)
);
CREATE TABLE IF NOT EXISTS chat_source_cuts (
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    PRIMARY KEY (owner_id, conversation_id, message_id)
);
CREATE INDEX IF NOT EXISTS idx_chat_memory_provenance
    ON chat_memories (owner_id, source_conversation_id, source_message_id);
CREATE INDEX IF NOT EXISTS idx_chat_message_revision ON chat_messages (owner_id, revision);
CREATE TABLE IF NOT EXISTS chat_decision_policies (
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    PRIMARY KEY (owner_id, conversation_id, agent_id)
);
CREATE TABLE IF NOT EXISTS chat_decision_messages (
    owner_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    PRIMARY KEY (owner_id, conversation_id, message_id)
);
"""


class ConversationNotFound(LookupError):
    pass


class ConversationConflict(ValueError):
    pass


_NOT_EXCLUDED = """NOT EXISTS (
    SELECT 1 FROM chat_context_exclusions x
    WHERE x.owner_id=chat_messages.owner_id AND x.conversation_id=chat_messages.conversation_id
      AND x.message_id=chat_messages.message_id
)"""
_VISIBLE_MESSAGE = _NOT_EXCLUDED + """ AND NOT EXISTS (
    SELECT 1 FROM chat_source_cuts x
    WHERE x.owner_id=chat_messages.owner_id AND x.conversation_id=chat_messages.conversation_id
      AND x.message_id=chat_messages.message_id
)"""
_CURRENT = re.compile(r"当前|目前|现在|最新|\b(?:current(?:ly)?|latest|now)\b", re.I)
_DECISION_MARKER = """(
    SELECT d.tool_name FROM chat_decision_messages d
    WHERE d.owner_id=chat_messages.owner_id AND d.conversation_id=chat_messages.conversation_id
      AND d.message_id=chat_messages.message_id
) AS decision_tool"""
_RECEIPT_TTL = 900


def _anchors(text):
    phrase = " ".join(text.casefold().strip(" 。.!！?？").split())
    anchors = {item.ident_norm for item in extract_identifiers(text)}
    if phrase:
        anchors.add(phrase)
    return anchors


def _contains_anchor(text, anchors):
    if not anchors:
        return False
    text = " ".join(text.casefold().split())
    literals = {item.ident_norm for item in extract_identifiers(text)}
    for anchor in anchors:
        if anchor in literals:
            return True
        if re.search(r"(?<![a-z0-9_/-])" + re.escape(anchor) + r"(?![a-z0-9_/-])", text):
            return True
    return False


def _context_message(row):
    item = dict(row)
    if item["decision_tool"] is None:
        del item["decision_tool"]
    return item


class ConversationMemory:
    def __init__(self, store, *, tokenizer=None, tools=None):
        self.tools = dict(tools or {})
        self.decision_memory_rules = {}
        for tool in self.tools.values():
            if isinstance(tool, DecisionTool):
                if tool.memory_key in self.decision_memory_rules:
                    raise ValueError("decision tools must have distinct memory keys")
                self.decision_memory_rules[tool.memory_key] = tool
        self.store = store
        self.db = store.conn
        self.count_tokens, self.tokenizer_name = resolve_token_counter(tokenizer)
        with store.transaction():
            if isinstance(store, PostgresStore):
                self.db.execute("SELECT pg_advisory_xact_lock(?)", (326547013,))
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    self.db.execute(statement)

    @contextmanager
    def _workspace(self, owner_id, *, create=False):
        with self.store.transaction():
            if create:
                self.db.execute(
                    """INSERT INTO chat_workspaces (owner_id, context_nonce) VALUES (?, ?)
                       ON CONFLICT (owner_id) DO NOTHING""",
                    (owner_id, token_hex(32)),
                )
            # BEGIN IMMEDIATE serializes SQLite writes. PostgreSQL only locks this workspace.
            row_lock = " FOR UPDATE" if isinstance(self.store, PostgresStore) else ""
            row = self.db.execute(
                "SELECT revision, context_nonce FROM chat_workspaces WHERE owner_id=?" + row_lock,
                (owner_id,),
            ).fetchone()
            if row is None:
                raise ConversationNotFound("workspace not found")
            yield row

    def _advance(self, owner_id, *dependencies):
        self.db.execute("UPDATE chat_workspaces SET revision=revision+1 WHERE owner_id=?", (owner_id,))
        self.db.executemany(
            """INSERT INTO chat_context_versions (owner_id, namespace, record_id, revision)
               VALUES (?, ?, ?, 1) ON CONFLICT (owner_id, namespace, record_id)
               DO UPDATE SET revision=chat_context_versions.revision+1""",
            [(owner_id, namespace, record_id) for namespace, record_id in sorted(set(dependencies))],
        )

    @staticmethod
    def _memory_dependency(conversation_id, conversation):
        agent_id = conversation["agent_id"]
        return ("private_memory", agent_id) if agent_id else ("conversation", conversation_id)

    def _revision(self, owner_id, namespace, record_id):
        row = self.db.execute(
            "SELECT revision FROM chat_context_versions WHERE owner_id=? AND namespace=? AND record_id=?",
            (owner_id, namespace, record_id),
        ).fetchone()
        return row["revision"] if row else 0

    def _role(self, owner_id, agent_id):
        row = self.db.execute(
            "SELECT name, instructions, tools_json FROM chat_roles WHERE owner_id=? AND agent_id=?",
            (owner_id, agent_id),
        ).fetchone()
        if row is None:
            raise ConversationNotFound("role not found")
        return {"agent_id": agent_id, "name": row["name"], "instructions": row["instructions"],
                "tools": json.loads(row["tools_json"])}

    def put_role(self, owner_id, agent_id, *, name, instructions="", tools=()):
        with self._workspace(owner_id, create=True):
            self.db.execute(
                """INSERT INTO chat_roles (owner_id, agent_id, name, instructions, tools_json)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (owner_id, agent_id) DO UPDATE SET
                     name=excluded.name, instructions=excluded.instructions, tools_json=excluded.tools_json""",
                (owner_id, agent_id, name, instructions, canonical_json(list(dict.fromkeys(tools)))),
            )
            self._advance(owner_id, ("role", agent_id))

    def _conversation(self, owner_id, conversation_id):
        row = self.db.execute(
            "SELECT kind, agent_id, last_seq FROM chat_conversations WHERE owner_id=? AND conversation_id=?",
            (owner_id, conversation_id),
        ).fetchone()
        if row is None:
            raise ConversationNotFound("conversation not found")
        return row

    def put_conversation(self, owner_id, conversation_id, *, kind, agent_id=None):
        if kind not in ("private", "group") or (kind == "private") != (agent_id is not None):
            raise ValueError("private conversations require agent_id; groups have members")
        with self._workspace(owner_id, create=True):
            if agent_id is not None:
                self._role(owner_id, agent_id)
            inserted = self.db.execute(
                """INSERT INTO chat_conversations (owner_id, conversation_id, kind, agent_id)
                   VALUES (?, ?, ?, ?) ON CONFLICT (owner_id, conversation_id) DO NOTHING""",
                (owner_id, conversation_id, kind, agent_id),
            )
            row = self._conversation(owner_id, conversation_id)
            if (row["kind"], row["agent_id"]) != (kind, agent_id):
                raise ConversationConflict("conversation identity is immutable")
            if inserted.rowcount:
                self._advance(owner_id, ("conversation", conversation_id))

    def set_member(self, owner_id, conversation_id, agent_id, *, present):
        with self._workspace(owner_id):
            conversation = self._conversation(owner_id, conversation_id)
            if conversation["kind"] != "group":
                raise ValueError("membership applies to groups")
            self._role(owner_id, agent_id)
            if present:
                change = self.db.execute(
                    """INSERT INTO chat_members (owner_id, conversation_id, agent_id, first_seq)
                       VALUES (?, ?, ?, ?) ON CONFLICT (owner_id, conversation_id, agent_id) DO NOTHING""",
                    (owner_id, conversation_id, agent_id, conversation["last_seq"] + 1),
                )
            else:
                change = self.db.execute(
                    "DELETE FROM chat_members WHERE owner_id=? AND conversation_id=? AND agent_id=?",
                    (owner_id, conversation_id, agent_id),
                )
            if change.rowcount:
                self._advance(owner_id, ("conversation", conversation_id))

    def _audience_floor(self, owner_id, conversation_id, conversation, agent_id):
        if conversation["kind"] == "private":
            if conversation["agent_id"] != agent_id:
                raise PermissionError("role does not participate in this conversation")
            return 1
        members = self.db.execute(
            "SELECT agent_id, first_seq FROM chat_members WHERE owner_id=? AND conversation_id=?",
            (owner_id, conversation_id),
        ).fetchall()
        if not any(row["agent_id"] == agent_id for row in members):
            raise PermissionError("role does not participate in this conversation")
        return max(int(row["first_seq"]) for row in members)

    def put_profile(self, owner_id, key, *, value, all_agents=False, agent_ids=(), group_ids=()):
        with self._workspace(owner_id, create=True):
            for agent_id in agent_ids:
                self._role(owner_id, agent_id)
            for group_id in group_ids:
                if self._conversation(owner_id, group_id)["kind"] != "group":
                    raise ValueError("profile group grant requires a group conversation")
            previous = self._profile_field(owner_id, key)
            self.db.execute(
                """INSERT INTO chat_profiles (owner_id, field_key, value, all_agents, agents_json, groups_json)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT (owner_id, field_key) DO UPDATE SET value=excluded.value,
                     all_agents=excluded.all_agents, agents_json=excluded.agents_json, groups_json=excluded.groups_json""",
                (owner_id, key, value, int(all_agents), canonical_json(sorted(set(agent_ids))), canonical_json(sorted(set(group_ids)))),
            )
            touched = self._withdraw_profile_echoes(owner_id, previous, {
                "value": value, "all_agents": all_agents,
                "agent_ids": sorted(set(agent_ids)), "group_ids": sorted(set(group_ids)),
            })
            self._advance(owner_id, ("profile", key), *touched)

    def _profile_field(self, owner_id, key):
        return next((row for row in self._profile_rows(owner_id) if row["key"] == key), None)

    def _profile_rows(self, owner_id):
        rows = self.db.execute(
            """SELECT p.*, COALESCE(v.revision, 0) AS revision
               FROM chat_profiles p LEFT JOIN chat_context_versions v
                 ON v.owner_id=p.owner_id AND v.namespace='profile' AND v.record_id=p.field_key
               WHERE p.owner_id=? ORDER BY p.field_key""",
            (owner_id,),
        ).fetchall()
        return [
            {"key": row["field_key"], "value": row["value"], "all_agents": bool(row["all_agents"]),
             "agent_ids": json.loads(row["agents_json"]), "group_ids": json.loads(row["groups_json"]),
             "revision": row["revision"]}
            for row in rows
        ]

    def list_profile(self, owner_id):
        return [{key: value for key, value in row.items() if key != "revision"} for row in self._profile_rows(owner_id)]

    def delete_profile(self, owner_id, key):
        with self._workspace(owner_id):
            previous = self._profile_field(owner_id, key)
            change = self.db.execute(
                "DELETE FROM chat_profiles WHERE owner_id=? AND field_key=?", (owner_id, key),
            )
            if change.rowcount:
                touched = self._withdraw_profile_echoes(owner_id, previous, None)
                self._advance(owner_id, ("profile", key), *touched)
            return bool(change.rowcount)

    def _withdraw_profile_echoes(self, owner_id, previous, current):
        if previous is None:
            return set()
        if current is None or current["value"] != previous["value"]:
            current = {"all_agents": False, "agent_ids": [], "group_ids": []}
        if all(previous[key] == current[key] for key in ("all_agents", "agent_ids", "group_ids")):
            return set()

        def allowed(field, conversation, agent_id):
            return (field["all_agents"] or agent_id in field["agent_ids"]) and (
                conversation["kind"] == "private" or conversation["conversation_id"] in field["group_ids"]
            )

        roots = set()
        anchors = _anchors(previous["value"])
        rows = self.db.execute(
            "SELECT conversation_id, kind FROM chat_conversations WHERE owner_id=?", (owner_id,),
        ).fetchall()
        for conversation in rows:
            conv_id = conversation["conversation_id"]
            if conversation["kind"] == "private" or conv_id in previous["group_ids"]:
                for row in self._bot_copies(owner_id, conv_id, anchors):
                    if allowed(previous, conversation, row["agent_id"]) and not allowed(current, conversation, row["agent_id"]):
                        roots.add((conv_id, row["message_id"]))
        return self._exclude_sources(owner_id, roots)

    def _context_policy(self, owner_id, conversation_id, conversation, agent_id):
        floor = self._audience_floor(owner_id, conversation_id, conversation, agent_id)
        role = self._role(owner_id, agent_id)
        fields = [
            field for field in self._profile_rows(owner_id)
            if (field["all_agents"] or agent_id in field["agent_ids"])
            and (conversation["kind"] == "private" or conversation_id in field["group_ids"])
        ]
        dependencies = {
            ("conversation", conversation_id), ("role", agent_id),
            self._memory_dependency(conversation_id, conversation),
        }
        versions = [(ns, key, self._revision(owner_id, ns, key)) for ns, key in sorted(dependencies)]
        versions.extend(("profile", field["key"], field["revision"]) for field in fields)
        version = sha256(canonical_json([floor, versions]).encode()).hexdigest()
        return floor, role, [{"key": field["key"], "value": field["value"]} for field in fields], version

    def _validate_receipt(self, owner_id, conversation_id, conversation, agent_id, token):
        _, role, _, version = self._context_policy(owner_id, conversation_id, conversation, agent_id)
        receipt = self.db.execute(
            """SELECT version, sources_json FROM chat_context_receipts
               WHERE token=? AND owner_id=? AND conversation_id=? AND agent_id=? AND expires_at>?""",
            (token, owner_id, conversation_id, agent_id, int(time.time())),
        ).fetchone()
        if receipt is None or receipt["version"] != version:
            raise ConversationConflict("context is stale or belongs to another role or conversation")
        return role, json.loads(receipt["sources_json"])

    def _decision_policy(self, scope):
        row = self.db.execute(
            """SELECT tool_name FROM chat_decision_policies
               WHERE owner_id=? AND conversation_id=? AND agent_id=?""",
            (scope.owner_id, scope.conversation_id, scope.agent_id),
        ).fetchone()
        return row["tool_name"] if row else None

    def set_decision_policy(self, owner_id, conversation_id, agent_id, tool_name):
        scope = ToolScope(owner_id, conversation_id, agent_id)
        with self._workspace(owner_id):
            conversation = self._conversation(owner_id, conversation_id)
            self._audience_floor(owner_id, conversation_id, conversation, agent_id)
            if tool_name is not None:
                tools = self._role(owner_id, agent_id)["tools"]
                if tool_name not in tools or not isinstance(self.tools.get(tool_name), DecisionTool):
                    raise PermissionError("decision tool is not authorized for this role")
            if tool_name == self._decision_policy(scope):
                return
            if tool_name is None:
                self.db.execute(
                    "DELETE FROM chat_decision_policies WHERE owner_id=? AND conversation_id=? AND agent_id=?",
                    (owner_id, conversation_id, agent_id),
                )
            else:
                self.db.execute(
                    """INSERT INTO chat_decision_policies (owner_id, conversation_id, agent_id, tool_name)
                       VALUES (?, ?, ?, ?) ON CONFLICT (owner_id, conversation_id, agent_id)
                       DO UPDATE SET tool_name=excluded.tool_name""",
                    (owner_id, conversation_id, agent_id, tool_name),
                )
            self._advance(owner_id, ("conversation", conversation_id))

    def _decision_tool(self, scope, role):
        name = self._decision_policy(scope)
        tool = self.tools.get(name)
        if name is None or name not in role["tools"] or not isinstance(tool, DecisionTool):
            raise PermissionError("decision tool is not authorized for this role")
        return name, tool

    def dispatch_tool(self, owner_id, conversation_id, agent_id, context_token, name, arguments, *, handlers=None):
        """Run a trusted host handler under the same authorization fence as publication."""
        scope = ToolScope(owner_id, conversation_id, agent_id)
        registry = self.tools if handlers is None else handlers
        with self._workspace(owner_id):
            conversation = self._conversation(owner_id, conversation_id)
            role, _ = self._validate_receipt(owner_id, conversation_id, conversation, agent_id, context_token)
            handler = registry.get(name)
            if (name not in role["tools"] or handler is None
                    or isinstance(handler, DecisionTool) or isinstance(self.tools.get(name), DecisionTool)):
                raise PermissionError("tool is not authorized for general execution")
            if isinstance(handler, ScopedTool):
                return handler.run(scope, arguments)
            return handler(arguments)

    def _stored_message(self, owner_id, conversation_id, message_id):
        return self.db.execute(
            """SELECT seq, agent_id, body, deleted FROM chat_messages
               WHERE owner_id=? AND conversation_id=? AND message_id=?""",
            (owner_id, conversation_id, message_id),
        ).fetchone()

    def append_message(self, owner_id, conversation_id, message_id, *, text, agent_id=None, context_token=None,
                       source_refs=None):
        if not text.strip():
            raise ValueError("message text must contain visible content")
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            first_seq = 1
            if agent_id is not None:
                first_seq = self._audience_floor(owner_id, conversation_id, conversation, agent_id)
                scope = ToolScope(owner_id, conversation_id, agent_id)
                tools = self._role(owner_id, agent_id)["tools"]
                if (self._decision_policy(scope) is not None
                        or any(isinstance(self.tools.get(name), DecisionTool) for name in tools)):
                    raise PermissionError("this role publishes through the decision endpoint")
            previous = self._stored_message(owner_id, conversation_id, message_id)
            if previous is not None:
                if (previous["deleted"] or previous["seq"] < first_seq
                        or self._excluded(owner_id, conversation_id, message_id)
                        or (previous["agent_id"], previous["body"]) != (agent_id, text)):
                    raise ConversationConflict("message ID is already in use")
                return {"message_id": message_id, "seq": previous["seq"], "replayed": True}
            sources = []
            if agent_id is not None:
                _, sources = self._validate_receipt(owner_id, conversation_id, conversation, agent_id, context_token)
                if source_refs is not None:
                    refs = {tuple(reference) for reference in source_refs}
                    if not refs.issubset({tuple(source) for source in sources}):
                        raise PermissionError("reply source was not visible in this context")
                    sources = sorted(refs)
            elif source_refs is not None:
                raise ValueError("only role replies can cite context sources")
            return self._write_message(owner_id, conversation_id, conversation, message_id, text, agent_id,
                                       workspace["revision"], sources)

    def _write_message(self, owner_id, conversation_id, conversation, message_id, text, agent_id, revision, sources):
        seq = conversation["last_seq"] + 1
        self.db.execute(
            """INSERT INTO chat_messages (owner_id, conversation_id, message_id, seq, revision, agent_id, body, search_text)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (owner_id, conversation_id, message_id, seq, revision + 1, agent_id, text,
             f" {tokenize_for_fts(text)} "),
        )
        self.db.execute(
            "UPDATE chat_conversations SET last_seq=? WHERE owner_id=? AND conversation_id=?",
            (seq, owner_id, conversation_id),
        )
        if sources:
            self.db.executemany(
                """INSERT INTO chat_reply_sources (
                       owner_id, source_conversation_id, source_message_id, conversation_id, message_id
                   ) VALUES (?, ?, ?, ?, ?)""",
                [(owner_id, source_id, source_msg, conversation_id, message_id) for source_id, source_msg in sources],
            )
        self._advance(owner_id, ("conversation", conversation_id))
        return {"message_id": message_id, "seq": seq, "replayed": False}

    def delete_message(self, owner_id, conversation_id, message_id):
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            original = self._stored_message(owner_id, conversation_id, message_id)
            if original is None or original["deleted"]:
                return False
            anchors = _anchors(original["body"])
            for row in self.db.execute(
                """SELECT value FROM chat_memories WHERE owner_id=? AND source_conversation_id=?
                   AND source_message_id=? AND deleted=0""", (owner_id, conversation_id, message_id),
            ).fetchall():
                anchors.update(_anchors(row["value"]))
            copies = self._source_copies(owner_id, conversation_id, message_id, anchors)
            change = self.db.execute(
                """UPDATE chat_messages SET body='', search_text='', deleted=1
                   WHERE owner_id=? AND conversation_id=? AND message_id=? AND deleted=0""",
                (owner_id, conversation_id, message_id),
            )
            if change.rowcount:
                self.db.execute(
                    """UPDATE chat_memories SET value='', search_text='', deleted=1, revision=?
                       WHERE owner_id=? AND source_conversation_id=? AND source_message_id=? AND deleted=0""",
                    (workspace["revision"] + 1, owner_id, conversation_id, message_id),
                )
                touched = self._exclude_sources(owner_id, {(conversation_id, message_id)} | copies)
                self._advance(owner_id, *touched, self._memory_dependency(conversation_id, conversation))
            return bool(change.rowcount)

    def _memory_source(self, owner_id, conversation_id, message_id, *, confirmed=False):
        source = self.db.execute(
            """SELECT seq, revision, agent_id, body FROM chat_messages
               WHERE owner_id=? AND conversation_id=? AND message_id=? AND deleted=0""",
            (owner_id, conversation_id, message_id),
        ).fetchone()
        if source is None:
            raise ConversationNotFound("memory source must be a visible message in this conversation")
        if self._excluded(owner_id, conversation_id, message_id, confirmed=confirmed):
            raise ConversationConflict("memory source has been excluded from model context")
        return source

    def _excluded(self, owner_id, conversation_id, message_id, *, confirmed=False):
        visible = _NOT_EXCLUDED if confirmed else _VISIBLE_MESSAGE
        return self.db.execute(
            f"""SELECT 1 FROM chat_messages WHERE owner_id=? AND conversation_id=? AND message_id=?
                AND NOT ({visible})""",
            (owner_id, conversation_id, message_id),
        ).fetchone() is not None

    @staticmethod
    def _source_subject(tool, source):
        return tool.subject(source["body"]) if source["agent_id"] is None else None

    def put_memory(self, owner_id, conversation_id, key, *, value, source_message_id):
        if not value.strip():
            raise ValueError("memory value must contain visible content")
        with self._workspace(owner_id):
            conversation = self._conversation(owner_id, conversation_id)
            self._put_memory(owner_id, conversation_id, conversation, key, value, source_message_id)

    def _put_memory(self, owner_id, conversation_id, conversation, key, value, source_message_id):
        scope_id = conversation["agent_id"] or conversation_id
        source = self._memory_source(owner_id, conversation_id, source_message_id)
        rule = self.decision_memory_rules.get(key)
        if rule is not None and self._source_subject(rule, source) != value:
            raise PermissionError("decision evidence must match the original user declaration")
        identity = (owner_id, conversation["kind"], scope_id, key)
        previous = self.db.execute(
            """SELECT value, revision, deleted FROM chat_memories
               WHERE owner_id=? AND kind=? AND scope_id=? AND memory_key=?""",
            identity,
        ).fetchone()
        if previous is not None and source["revision"] <= previous["revision"]:
            if source["revision"] == previous["revision"] and not previous["deleted"] and previous["value"] == value:
                return
            raise ConversationConflict("memory update requires a newer source message")
        self.db.execute(
            """INSERT INTO chat_memories
               (owner_id, kind, scope_id, memory_key, value, search_text, source_conversation_id,
                source_message_id, source_seq, revision)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (owner_id, kind, scope_id, memory_key) DO UPDATE SET value=excluded.value,
                 search_text=excluded.search_text, source_conversation_id=excluded.source_conversation_id,
                 source_message_id=excluded.source_message_id, source_seq=excluded.source_seq,
                 revision=excluded.revision, deleted=0""",
            (*identity, value, f" {tokenize_for_fts(f'{key} {value}')} ", conversation_id,
             source_message_id, source["seq"], source["revision"]),
        )
        self.db.execute(
            """INSERT INTO chat_memory_sources (owner_id, kind, scope_id, memory_key, conversation_id, message_id)
               VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
            (*identity, conversation_id, source_message_id),
        )
        self._advance(owner_id, self._memory_dependency(conversation_id, conversation))

    def collect_decision_evidence(self, owner_id, conversation_id, agent_id, context_token, source_message_id,
                                  *, proposed_value=None):
        scope = ToolScope(owner_id, conversation_id, agent_id)
        with self._workspace(owner_id):
            conversation = self._conversation(owner_id, conversation_id)
            role, sources = self._validate_receipt(owner_id, conversation_id, conversation, agent_id, context_token)
            _, tool = self._decision_tool(scope, role)
            if [conversation_id, source_message_id] not in sources:
                raise PermissionError("decision evidence was not visible in this context")
            source = self._memory_source(owner_id, conversation_id, source_message_id)
            value = self._source_subject(tool, source)
            if value is None or (proposed_value is not None and proposed_value != value):
                raise PermissionError("decision evidence must match the original user declaration")
            self._put_memory(owner_id, conversation_id, conversation, tool.memory_key, value, source_message_id)
            return {"key": tool.memory_key, "value": value, "source_message_id": source_message_id}

    def _decision_evidence(self, scope, conversation, first_seq, tool):
        fact = self.db.execute(
            """SELECT value, source_conversation_id, source_message_id, revision FROM chat_memories
               WHERE owner_id=? AND kind=? AND scope_id=? AND memory_key=? AND source_seq>=? AND deleted=0""",
            (scope.owner_id, conversation["kind"], conversation["agent_id"] or scope.conversation_id,
             tool.memory_key, first_seq),
        ).fetchone()
        if fact is None:
            return None
        try:
            source = self._memory_source(
                scope.owner_id, fact["source_conversation_id"], fact["source_message_id"], confirmed=True,
            )
        except (ConversationNotFound, ConversationConflict):
            return None
        value = self._source_subject(tool, source)
        return fact if value is not None and value == fact["value"] else None

    def _has_unconfirmed_change(self, scope, conversation, first_seq, fact, tool):
        if conversation["kind"] == "private":
            visible = "c.kind='private' AND c.agent_id=?"
            arguments = (scope.agent_id,)
        else:
            visible = "chat_messages.conversation_id=? AND chat_messages.seq>=?"
            arguments = (scope.conversation_id, first_seq)
        rows = self.db.execute(
            f"""SELECT body FROM chat_messages
                JOIN chat_conversations c ON c.owner_id=chat_messages.owner_id
                  AND c.conversation_id=chat_messages.conversation_id
                WHERE chat_messages.owner_id=? AND chat_messages.agent_id IS NULL
                  AND chat_messages.revision>? AND chat_messages.deleted=0 AND {visible} AND {_VISIBLE_MESSAGE}
                ORDER BY chat_messages.revision DESC""",
            (scope.owner_id, fact["revision"], *arguments),
        )
        for row in rows:
            value = tool.subject(row["body"])
            if value is not None:
                return value != fact["value"]
        return False

    def publish_decision(self, owner_id, conversation_id, agent_id, message_id, context_token):
        scope = ToolScope(owner_id, conversation_id, agent_id)
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            first_seq = self._audience_floor(owner_id, conversation_id, conversation, agent_id)
            tool_name, tool = self._decision_tool(scope, self._role(owner_id, agent_id))
            previous = self._stored_message(owner_id, conversation_id, message_id)
            if previous is not None:
                marker = self.db.execute(
                    """SELECT tool_name FROM chat_decision_messages
                       WHERE owner_id=? AND conversation_id=? AND message_id=?""",
                    (owner_id, conversation_id, message_id),
                ).fetchone()
                if (marker is None or marker["tool_name"] != tool_name or previous["agent_id"] != agent_id
                        or previous["deleted"] or previous["seq"] < first_seq
                        or self._excluded(owner_id, conversation_id, message_id)):
                    raise ConversationConflict("decision message ID is already in use or unavailable")
                return {"message_id": message_id, "seq": previous["seq"], "replayed": True,
                        "outcome": json.loads(previous["body"])}
            self._validate_receipt(owner_id, conversation_id, conversation, agent_id, context_token)
            fact = self._decision_evidence(scope, conversation, first_seq, tool)
            if fact is not None and self._has_unconfirmed_change(scope, conversation, first_seq, fact, tool):
                outcome = {"decision": "WAIT", "subject": None, "reason_code": "UNCONFIRMED_CHANGE",
                           "reason": "存在更新的用户声明，等待确认。"}
                fact = None
            else:
                outcome = tool.evaluate(scope, fact["value"] if fact is not None else None)
            sources = [(fact["source_conversation_id"], fact["source_message_id"])] if fact is not None else []
            published = self._write_message(owner_id, conversation_id, conversation, message_id,
                                            canonical_json(outcome), agent_id, workspace["revision"], sources)
            self.db.execute(
                """INSERT INTO chat_decision_messages (owner_id, conversation_id, message_id, tool_name)
                   VALUES (?, ?, ?, ?)""",
                (owner_id, conversation_id, message_id, tool_name),
            )
            return {**published, "outcome": outcome}

    def _bot_copies(self, owner_id, conversation_id, anchors, *, after_revision=0):
        if not anchors:
            return []
        rows = self.db.execute(
            f"""SELECT message_id, agent_id, body FROM chat_messages WHERE owner_id=? AND conversation_id=?
                AND revision>? AND agent_id IS NOT NULL AND deleted=0 AND {_VISIBLE_MESSAGE}""",
            (owner_id, conversation_id, after_revision),
        ).fetchall()
        return [row for row in rows if _contains_anchor(row["body"], anchors)]

    def _source_copies(self, owner_id, conversation_id, message_id, anchors):
        conversation = self._conversation(owner_id, conversation_id)
        source = self.db.execute(
            "SELECT revision FROM chat_messages WHERE owner_id=? AND conversation_id=? AND message_id=?",
            (owner_id, conversation_id, message_id),
        ).fetchone()
        if source is None:
            return set()
        rooms = [conversation_id]
        if conversation["kind"] == "private":
            rooms = [row["conversation_id"] for row in self.db.execute(
                "SELECT conversation_id FROM chat_conversations WHERE owner_id=? AND kind='private' AND agent_id=?",
                (owner_id, conversation["agent_id"]),
            ).fetchall()]
        return {(room, row["message_id"]) for room in rooms
                for row in self._bot_copies(owner_id, room, anchors, after_revision=source["revision"])}

    def _exclude_sources(self, owner_id, roots, *, raw_only=()):
        if raw_only:
            self.db.executemany(
                """INSERT INTO chat_source_cuts (owner_id, conversation_id, message_id)
                   VALUES (?, ?, ?) ON CONFLICT DO NOTHING""",
                [(owner_id, *root) for root in sorted(raw_only)],
            )
        affected = set()
        roots = sorted(roots)
        for offset in range(0, len(roots), 200):
            batch = roots[offset:offset + 200]
            values = ", ".join("(CAST(? AS TEXT), CAST(? AS TEXT))" for _ in batch)
            rows = self.db.execute(
                f"""WITH RECURSIVE revoked(conversation_id, message_id) AS (
                        VALUES {values}
                        UNION
                        SELECT edge.conversation_id, edge.message_id
                        FROM chat_reply_sources edge JOIN revoked r
                          ON edge.source_conversation_id=r.conversation_id AND edge.source_message_id=r.message_id
                        WHERE edge.owner_id=?
                    )
                    SELECT conversation_id, message_id FROM revoked""",
                (*(part for root in batch for part in root), owner_id),
            ).fetchall()
            affected.update((row["conversation_id"], row["message_id"]) for row in rows)
        affected.difference_update(raw_only)
        if affected:
            self.db.executemany(
                """INSERT INTO chat_context_exclusions (owner_id, conversation_id, message_id)
                   VALUES (?, ?, ?) ON CONFLICT DO NOTHING""",
                [(owner_id, *root) for root in sorted(affected)],
            )
        dependencies = set()
        for conv_id in {conv_id for conv_id, _ in affected.union(raw_only)}:
            dependencies.add(("conversation", conv_id))
            dependencies.add(self._memory_dependency(conv_id, self._conversation(owner_id, conv_id)))
        return dependencies

    def _recorded_sources(self, identity):
        return {(row["conversation_id"], row["message_id"]) for row in self.db.execute(
            """SELECT conversation_id, message_id FROM chat_memory_sources
               WHERE owner_id=? AND kind=? AND scope_id=? AND memory_key=?""", identity,
        ).fetchall()}

    def delete_memory(self, owner_id, conversation_id, key):
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            identity = (owner_id, conversation["kind"], conversation["agent_id"] or conversation_id, key)
            current = self.db.execute(
                """SELECT value, source_conversation_id, source_message_id FROM chat_memories
                   WHERE owner_id=? AND kind=? AND scope_id=? AND memory_key=? AND deleted=0""",
                identity,
            ).fetchone()
            if current is None:
                return False
            current_source = (current["source_conversation_id"], current["source_message_id"])
            sources = self._recorded_sources(identity) | {current_source}
            revoked = set()
            confirmed_anchors = _anchors(current["value"])
            for source in sources:
                siblings = self.db.execute(
                    """SELECT memory_key, value FROM chat_memories WHERE owner_id=? AND kind=? AND scope_id=?
                       AND memory_key<>? AND source_conversation_id=? AND source_message_id=? AND deleted=0""",
                    (*identity, *source),
                ).fetchall()
                anchors = confirmed_anchors.copy()
                if source != current_source:
                    original = self._stored_message(owner_id, *source)
                    if original is not None:
                        retained = set().union(*(_anchors(sibling["value"]) for sibling in siblings))
                        anchors.update({item.ident_norm for item in extract_identifiers(original["body"])} - retained)
                for sibling in siblings:
                    if _contains_anchor(sibling["value"], confirmed_anchors):
                        self.db.execute(
                            """UPDATE chat_memories SET value='', search_text='', deleted=1, revision=?
                               WHERE owner_id=? AND kind=? AND scope_id=? AND memory_key=?""",
                            (workspace["revision"] + 1, *identity[:3], sibling["memory_key"]),
                        )
                # A shared raw declaration can contain independent confirmed facts.
                # Suppress that raw text while retaining siblings and their unrelated replies.
                if not siblings:
                    revoked.add(source)
                revoked.update(self._source_copies(owner_id, *source, anchors))
            touched = self._exclude_sources(owner_id, revoked, raw_only=sources)
            self.db.execute(
                """UPDATE chat_memories SET value='', search_text='', deleted=1, revision=?
                   WHERE owner_id=? AND kind=? AND scope_id=? AND memory_key=?""",
                (workspace["revision"] + 1, *identity),
            )
            self._advance(owner_id, *touched, self._memory_dependency(conversation_id, conversation))
            return True

    def _memories(self, owner_id, kind, scope_id, first_seq, query, previous_source):
        terms = search_terms(query)
        score, patterns = lexical_score(terms, column="match_text")
        minimum_score = "WHERE score>0" if query else ""
        pinned = ""
        if previous_source is not None:
            pinned = """ + CASE WHEN EXISTS (
                SELECT 1 FROM chat_memory_sources s WHERE s.owner_id=v.owner_id AND s.kind=v.kind
                  AND s.scope_id=v.scope_id AND s.memory_key=v.memory_key AND s.conversation_id=? AND s.message_id=?
            ) THEN 2 ELSE 0 END"""
        # Restrict the candidate set by owner, scope, and provenance sequence in SQL.
        rows = self.db.execute(
            f"""SELECT key, value, source_conversation_id, source_message_id FROM (
                    SELECT memory_key AS key, value, source_conversation_id, source_message_id,
                           revision, ({score}{pinned}) AS score FROM (
                        SELECT m.*, m.search_text || COALESCE((
                            SELECT search_text FROM chat_messages WHERE owner_id=m.owner_id
                              AND conversation_id=m.source_conversation_id AND message_id=m.source_message_id
                              AND deleted=0 AND {_VISIBLE_MESSAGE}
                        ), '') AS match_text
                        FROM chat_memories m WHERE owner_id=? AND kind=? AND scope_id=? AND source_seq>=?
                          AND deleted=0 AND NOT EXISTS (
                              SELECT 1 FROM chat_context_exclusions x
                              WHERE x.owner_id=m.owner_id AND x.conversation_id=m.source_conversation_id
                                AND x.message_id=m.source_message_id
                          )
                    ) AS v
                ) AS scored_memories {minimum_score}
                ORDER BY score DESC, revision DESC, key LIMIT 12""",
            (*patterns, *(previous_source or ()), owner_id, kind, scope_id, first_seq),
        ).fetchall()
        return [dict(row) for row in rows]

    def _superseded(self, owner_id, conversation_id, kind, scope_id, memories):
        sources = set()
        stale = set()
        for item in memories:
            current = (item["source_conversation_id"], item["source_message_id"])
            previous = self._recorded_sources((owner_id, kind, scope_id, item["key"])) - {current}
            for source in previous:
                row = self._stored_message(owner_id, *source)
                if row is not None and not row["deleted"]:
                    sources.add(source)
                    stale.update(reference.ident_norm for reference in extract_identifiers(row["body"]))
        current_anchors = set().union(*(_anchors(item["value"]) for item in memories))
        return {msg for room, msg in sources if room == conversation_id}, stale - current_anchors

    def _history(self, owner_id, conversation_id, first_seq, before_seq, query):
        terms = search_terms(query)
        if not terms or before_seq <= first_seq:
            return []
        score, patterns = lexical_score(terms)
        rows = self.db.execute(
            f"""WITH scored AS (
                    SELECT message_id, seq, agent_id, body AS text, {_DECISION_MARKER}, ({score}) AS score
                    FROM chat_messages WHERE owner_id=? AND conversation_id=? AND seq>=? AND seq<? AND deleted=0
                      AND {_VISIBLE_MESSAGE}
                ), ranked AS (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY (agent_id IS NULL), CASE WHEN agent_id IS NULL THEN message_id ELSE text END
                        ORDER BY seq DESC
                    ) AS occurrence
                    FROM scored WHERE score>0
                )
                SELECT message_id, seq, agent_id, text, decision_tool FROM ranked WHERE occurrence=1
                ORDER BY (agent_id IS NULL) DESC, score DESC, seq DESC LIMIT 8""",
            (*patterns, owner_id, conversation_id, first_seq, before_seq),
        ).fetchall()
        return [_context_message(row) for row in rows]

    def _visible_messages(self, owner_id, conversation_id, first_seq, limit):
        if limit <= 0:
            return []
        rows = self.db.execute(
            f"""SELECT message_id, seq, agent_id, body AS text, {_DECISION_MARKER} FROM chat_messages
                WHERE owner_id=? AND conversation_id=? AND seq>=? AND deleted=0 AND {_VISIBLE_MESSAGE}
                ORDER BY seq DESC LIMIT ?""",
            (owner_id, conversation_id, first_seq, limit),
        ).fetchall()
        return [_context_message(row) for row in rows]

    def context(self, owner_id, conversation_id, agent_id, *, query="", token_budget=2048, recent_limit=24,
                include_prompt=False, user_message_id=None):
        if (isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1
                or isinstance(recent_limit, bool) or not isinstance(recent_limit, int) or recent_limit < 0):
            raise ValueError("invalid context size")
        query = query.strip()
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            first_seq, role, profile, version = self._context_policy(
                owner_id, conversation_id, conversation, agent_id,
            )
            user_message = None
            if not query or include_prompt or user_message_id is not None:
                selected = "AND message_id=?" if user_message_id is not None else ""
                user_message = self.db.execute(
                    f"""SELECT message_id, body FROM chat_messages WHERE owner_id=? AND conversation_id=?
                        AND seq>=? AND agent_id IS NULL AND deleted=0 AND {_VISIBLE_MESSAGE} {selected}
                        ORDER BY seq DESC LIMIT 1""",
                    (owner_id, conversation_id, first_seq, *([user_message_id] if selected else [])),
                ).fetchone()
                if user_message is None and (include_prompt or user_message_id is not None):
                    raise ConversationNotFound("no matching visible user message in this conversation")
            recent = self._visible_messages(owner_id, conversation_id, first_seq, recent_limit)
            previous_source = (conversation_id, user_message["message_id"]) if not query and user_message else None
            query = query or (user_message["body"] if user_message else "")
            kind = conversation["kind"]
            scope_id = conversation["agent_id"] or conversation_id
            memories = self._memories(owner_id, kind, scope_id, first_seq, query, previous_source)
            before_seq = recent[-1]["seq"] if recent else conversation["last_seq"] + 1
            history = self._history(owner_id, conversation_id, first_seq, before_seq, query)
            if _CURRENT.search(query) and not compares_versions(query):
                obsolete, anchors = self._superseded(owner_id, conversation_id, kind, scope_id, memories)

                def current(turn):
                    return turn["message_id"] not in obsolete and not (
                        turn["agent_id"] is not None and _contains_anchor(turn["text"], anchors)
                    )

                recent = [turn for turn in recent if current(turn)]
                history = [turn for turn in history if current(turn)]

            packet, serialized = pack_context(
                role, profile, memories, history, recent, token_budget, count=self.count_tokens,
            )
            sources = {
                (conversation_id, item["message_id"]) for name in ("history", "messages") for item in packet[name]
            }
            sources.update((item["source_conversation_id"], item["source_message_id"]) for item in packet["memories"])
            if include_prompt:
                sources.add((conversation_id, user_message["message_id"]))
            decision_tool = self._decision_policy(ToolScope(owner_id, conversation_id, agent_id))
            token = sha256(canonical_json([workspace["context_nonce"], token_hex(32)]).encode()).hexdigest()
            now = int(time.time())
            self.db.execute("DELETE FROM chat_context_receipts WHERE owner_id=? AND expires_at<=?", (owner_id, now))
            self.db.execute(
                """INSERT INTO chat_context_receipts
                   (token, owner_id, conversation_id, agent_id, version, sources_json, expires_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (token, owner_id, conversation_id, agent_id, version, canonical_json(sorted(sources)), now + _RECEIPT_TTL),
            )
        return {
            "context": serialized,
            "context_token": token,
            "token_count": self.count_tokens(serialized),
            "tokenizer": self.tokenizer_name,
            **({"decision_tool": decision_tool} if decision_tool else {}),
            **({"model_messages": model_messages(packet, user_message["body"])} if include_prompt else {}),
        }
