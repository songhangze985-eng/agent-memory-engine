"""Persistent role, profile, and conversation memory for the product API."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from secrets import token_hex

from agentmem_core.storage.postgres import PostgresStore
from agentmem_core.textutil import resolve_token_counter, tokenize_for_fts, trim_to_token_budget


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
"""


class ConversationNotFound(LookupError):
    pass


class ConversationConflict(ValueError):
    pass


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _terms(text):
    tokens = tuple(dict.fromkeys(tokenize_for_fts(text).split()))
    words = tuple(token for token in tokens if len(token) > 1)
    return (words or tokens)[:20]


def _lexical_score(terms):
    expression = " + ".join("CASE WHEN search_text LIKE ? ESCAPE '!' THEN 1 ELSE 0 END" for _ in terms)
    escaped = (term.replace("!", "!!").replace("%", "!%").replace("_", "!_") for term in terms)
    return expression or "0 * revision", tuple(f"% {term} %" for term in escaped)


class ConversationMemory:
    def __init__(self, store, *, tokenizer=None):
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

    def _advance(self, owner_id):
        self.db.execute(
            "UPDATE chat_workspaces SET revision=revision+1, context_nonce=? WHERE owner_id=?",
            (token_hex(32), owner_id),
        )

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
                (owner_id, agent_id, name, instructions, _json(list(dict.fromkeys(tools)))),
            )
            self._advance(owner_id)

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
                self._advance(owner_id)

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
                self._advance(owner_id)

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
            self.db.execute(
                """INSERT INTO chat_profiles (owner_id, field_key, value, all_agents, agents_json, groups_json)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT (owner_id, field_key) DO UPDATE SET value=excluded.value,
                     all_agents=excluded.all_agents, agents_json=excluded.agents_json, groups_json=excluded.groups_json""",
                (owner_id, key, value, int(all_agents), _json(sorted(set(agent_ids))), _json(sorted(set(group_ids)))),
            )
            self._advance(owner_id)

    def list_profile(self, owner_id):
        rows = self.db.execute(
            "SELECT * FROM chat_profiles WHERE owner_id=? ORDER BY field_key", (owner_id,),
        ).fetchall()
        return [
            {"key": row["field_key"], "value": row["value"], "all_agents": bool(row["all_agents"]),
             "agent_ids": json.loads(row["agents_json"]), "group_ids": json.loads(row["groups_json"])}
            for row in rows
        ]

    def delete_profile(self, owner_id, key):
        with self._workspace(owner_id):
            change = self.db.execute(
                "DELETE FROM chat_profiles WHERE owner_id=? AND field_key=?", (owner_id, key),
            )
            if change.rowcount:
                self._advance(owner_id)
            return bool(change.rowcount)

    @staticmethod
    def _context_token(owner_id, conversation_id, agent_id, nonce):
        return sha256(_json([owner_id, conversation_id, agent_id, nonce]).encode()).hexdigest()

    def append_message(self, owner_id, conversation_id, message_id, *, text, agent_id=None, context_token=None):
        if not text.strip():
            raise ValueError("message text must contain visible content")
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            if agent_id is not None:
                self._audience_floor(owner_id, conversation_id, conversation, agent_id)
            previous = self.db.execute(
                """SELECT seq, agent_id, body, deleted FROM chat_messages
                   WHERE owner_id=? AND conversation_id=? AND message_id=?""",
                (owner_id, conversation_id, message_id),
            ).fetchone()
            if previous is not None:
                if previous["deleted"] or (previous["agent_id"], previous["body"]) != (agent_id, text):
                    raise ConversationConflict("message ID is already in use")
                return {"message_id": message_id, "seq": previous["seq"], "replayed": True}
            if agent_id is not None:
                current_token = self._context_token(owner_id, conversation_id, agent_id, workspace["context_nonce"])
                if context_token != current_token:
                    raise ConversationConflict("context is stale or belongs to another role or conversation")
            seq = conversation["last_seq"] + 1
            self.db.execute(
                """INSERT INTO chat_messages (owner_id, conversation_id, message_id, seq, revision, agent_id, body, search_text)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (owner_id, conversation_id, message_id, seq, workspace["revision"] + 1, agent_id, text,
                 f" {tokenize_for_fts(text)} "),
            )
            self.db.execute(
                "UPDATE chat_conversations SET last_seq=? WHERE owner_id=? AND conversation_id=?",
                (seq, owner_id, conversation_id),
            )
            self._advance(owner_id)
            return {"message_id": message_id, "seq": seq, "replayed": False}

    def delete_message(self, owner_id, conversation_id, message_id):
        with self._workspace(owner_id) as workspace:
            self._conversation(owner_id, conversation_id)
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
                self._advance(owner_id)
            return bool(change.rowcount)

    def put_memory(self, owner_id, conversation_id, key, *, value, source_message_id):
        if not value.strip():
            raise ValueError("memory value must contain visible content")
        with self._workspace(owner_id):
            conversation = self._conversation(owner_id, conversation_id)
            scope_id = conversation["agent_id"] or conversation_id
            source = self.db.execute(
                """SELECT seq, revision FROM chat_messages
                   WHERE owner_id=? AND conversation_id=? AND message_id=? AND deleted=0""",
                (owner_id, conversation_id, source_message_id),
            ).fetchone()
            if source is None:
                raise ConversationNotFound("memory source must be a visible message in this conversation")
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
            self._advance(owner_id)

    def delete_memory(self, owner_id, conversation_id, key):
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            change = self.db.execute(
                """UPDATE chat_memories SET value='', search_text='', deleted=1, revision=?
                   WHERE owner_id=? AND kind=? AND scope_id=? AND memory_key=? AND deleted=0""",
                (workspace["revision"] + 1, owner_id, conversation["kind"], conversation["agent_id"] or conversation_id, key),
            )
            if change.rowcount:
                self._advance(owner_id)
            return bool(change.rowcount)

    def _memories(self, owner_id, kind, scope_id, first_seq, query):
        score, patterns = _lexical_score(_terms(query))
        # Restrict the candidate set by owner, scope, and provenance sequence in SQL.
        rows = self.db.execute(
            f"""SELECT memory_key AS key, value, source_conversation_id, source_message_id, ({score}) AS score
                FROM chat_memories WHERE owner_id=? AND kind=? AND scope_id=? AND source_seq>=? AND deleted=0
                ORDER BY score DESC, revision DESC, memory_key LIMIT 12""",
            (*patterns, owner_id, kind, scope_id, first_seq),
        ).fetchall()
        return [{key: row[key] for key in ("key", "value", "source_conversation_id", "source_message_id")} for row in rows]

    def _history(self, owner_id, conversation_id, first_seq, before_seq, query):
        terms = _terms(query)
        if not terms or before_seq <= first_seq:
            return []
        score, patterns = _lexical_score(terms)
        rows = self.db.execute(
            f"""SELECT message_id, seq, agent_id, text FROM (
                    SELECT message_id, seq, agent_id, body AS text, ({score}) AS score
                    FROM chat_messages WHERE owner_id=? AND conversation_id=? AND seq>=? AND seq<? AND deleted=0
                ) AS visible_history WHERE score>0 ORDER BY score DESC, seq DESC LIMIT 8""",
            (*patterns, owner_id, conversation_id, first_seq, before_seq),
        ).fetchall()
        return [dict(row) for row in rows]

    def context(self, owner_id, conversation_id, agent_id, *, query="", token_budget=2048, recent_limit=24):
        if token_budget < 1 or recent_limit < 0:
            raise ValueError("invalid context size")
        with self._workspace(owner_id) as workspace:
            conversation = self._conversation(owner_id, conversation_id)
            first_seq = self._audience_floor(owner_id, conversation_id, conversation, agent_id)
            role = self._role(owner_id, agent_id)
            profile = [
                {"key": field["key"], "value": field["value"]}
                for field in self.list_profile(owner_id)
                if (field["all_agents"] or agent_id in field["agent_ids"])
                and (conversation["kind"] == "private" or conversation_id in field["group_ids"])
            ]
            recent = [dict(row) for row in self.db.execute(
                """SELECT message_id, seq, agent_id, body AS text FROM chat_messages
                   WHERE owner_id=? AND conversation_id=? AND seq>=? AND deleted=0
                   ORDER BY seq DESC LIMIT ?""",
                (owner_id, conversation_id, first_seq, recent_limit),
            ).fetchall()]
            query = query or (recent[0]["text"] if recent else "")
            memories = self._memories(
                owner_id, conversation["kind"], conversation["agent_id"] or conversation_id, first_seq, query,
            )
            before_seq = recent[-1]["seq"] if recent else conversation["last_seq"] + 1
            history = self._history(owner_id, conversation_id, first_seq, before_seq, query)

        packet = {"role": role, "profile": [], "memories": [], "history": [], "messages": []}
        serialized = _json(packet)
        if self.count_tokens(serialized) > token_budget:
            raise ValueError("token budget cannot fit the role configuration")

        def add(section, item, *, prepend=False):
            nonlocal serialized
            items = packet[section]
            index = 0 if prepend else len(items)
            items.insert(index, item)
            candidate = _json(packet)
            if self.count_tokens(candidate) <= token_budget:
                serialized = candidate
                return True
            items.pop(index)
            return False

        if recent and not add("messages", recent[0]):
            # Keep a useful prefix of the newest turn when it alone exceeds the budget.
            latest = {**recent[0], "truncated": True}

            def count_with_latest(text):
                candidate = {**packet, "messages": [{**latest, "text": text}]}
                return self.count_tokens(_json(candidate))

            shortened = trim_to_token_budget(latest["text"], token_budget, count_with_latest)
            if shortened:
                add("messages", {**latest, "text": shortened})
        for field in profile:
            add("profile", field)
        for memory in memories:
            add("memories", memory)
        for turn in history:
            add("history", turn)
        for message in recent[1:]:
            add("messages", message, prepend=True)
        return {
            "context": serialized,
            "context_token": self._context_token(owner_id, conversation_id, agent_id, workspace["context_nonce"]),
            "token_count": self.count_tokens(serialized),
            "tokenizer": self.tokenizer_name,
        }
