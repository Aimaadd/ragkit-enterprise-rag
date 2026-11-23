"""PostgreSQL metadata store (psycopg 3, async pool)."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import resources
from typing import Any
from uuid import UUID

from ragkit.core.errors import optional_import
from ragkit.core.interfaces import MetadataStore
from ragkit.core.models import (
    AuditEvent,
    Chunk,
    ConversationRecord,
    DocumentRecord,
    DocumentStatus,
    Feedback,
    IngestionFailure,
    MessageRecord,
    utcnow,
)
from ragkit.core.registry import register
from ragkit.storage.errors import ConflictError, NotFoundError, StorageError

DEFAULT_DSN = "postgresql://rag:dev@localhost:5432/rag"
_MIGRATION_LOCK_KEY = 0x7261676B  # "ragk"

_DOC_COLUMNS = (
    "id, connector, source_system, source_id, title, url, version, status, valid_from, valid_to, "
    "owner, language, mime_type, content_hash, raw_object_key, metadata, source_updated_at, "
    "updated_at"
)
_DOC_SELECT = (
    f"SELECT {_DOC_COLUMNS}, "
    "ARRAY(SELECT a.principal FROM document_acl a WHERE a.document_id = d.id ORDER BY a.principal)"
    " AS acl FROM documents d"
)
_CHUNK_COLUMNS = (
    "id, document_id, chunk_index, content, embedding_text, section_path, page, token_count, "
    "kind, parent_id, metadata"
)
_MESSAGE_COLUMNS = (
    "id, conversation_id, role, content, retrieved_chunk_ids, citations, model, latency_ms, "
    "tokens_in, tokens_out, feedback, feedback_comment, created_at"
)


def migration_files() -> list[tuple[str, str]]:
    """``(name, sql)`` of the bundled migrations, in lexical order."""
    sql_dir = resources.files("ragkit.storage") / "sql"
    files = [f for f in sql_dir.iterdir() if f.name.endswith(".sql")]
    return [(f.name, f.read_text(encoding="utf-8")) for f in sorted(files, key=lambda f: f.name)]


@register("metadata_store", "postgres")
class PostgresMetadataStore(MetadataStore):
    """Metadata store on PostgreSQL 16.

    Options: ``dsn`` (default ``$RAGKIT_PG_DSN`` or the docker-compose DSN), ``min_size`` (1),
    ``max_size`` (10), ``statement_timeout_ms`` (30000, 0 = none), ``connect_timeout`` (30 s),
    ``pseudonymize_audit`` (GDPR erasure keeps audit rows but replaces the user id by a random
    token; requires UPDATE on ``audit_events``, default true).

    The chunk table is shared with the index implementations (vector tables reference
    ``chunks(id) ON DELETE CASCADE`` and a tsvector column is added to it), so chunks are only
    ever deleted and inserted by id; the table is never recreated.
    """

    def __init__(
        self,
        dsn: str | None = None,
        min_size: int = 1,
        max_size: int = 10,
        statement_timeout_ms: int = 30_000,
        connect_timeout: float = 30.0,
        pseudonymize_audit: bool = True,
    ):
        self._dsn = dsn or os.environ.get("RAGKIT_PG_DSN") or DEFAULT_DSN
        self._min_size = min_size
        self._max_size = max_size
        self._statement_timeout_ms = statement_timeout_ms
        self._connect_timeout = connect_timeout
        self._pseudonymize_audit = pseudonymize_audit
        self._pool: Any = None

    # ------------------------------------------------------------------ lifecycle

    @property
    def dsn(self) -> str:
        return self._dsn

    @property
    def pool(self) -> Any:
        """The ``psycopg_pool.AsyncConnectionPool`` (rows are dicts, session timezone is UTC)."""
        if self._pool is None:
            raise StorageError("PostgresMetadataStore is not started (call startup() first)")
        return self._pool

    def connection(self) -> Any:
        """Async context manager yielding a pooled connection (commits on success)."""
        return self.pool.connection()

    async def startup(self) -> None:
        if self._pool is not None:
            return
        pool_mod = optional_import("psycopg_pool", "postgres")
        rows = optional_import("psycopg.rows", "postgres")
        options = "-c timezone=UTC"
        if self._statement_timeout_ms:
            options += f" -c statement_timeout={int(self._statement_timeout_ms)}"
        pool = pool_mod.AsyncConnectionPool(
            self._dsn,
            min_size=self._min_size,
            max_size=self._max_size,
            kwargs={"row_factory": rows.dict_row, "options": options},
            open=False,
        )
        await pool.open(wait=True, timeout=self._connect_timeout)
        self._pool = pool

    async def aclose(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            await pool.close()

    async def healthcheck(self) -> bool:
        async with self.connection() as conn:
            await conn.execute("SELECT 1")
        return True

    async def migrate(self) -> None:
        """Apply ``storage/sql/*.sql`` in lexical order, once each, under an advisory lock."""
        psycopg = optional_import("psycopg", "postgres")
        async with await psycopg.AsyncConnection.connect(
            self._dsn, autocommit=True, connect_timeout=int(self._connect_timeout)
        ) as conn:
            await conn.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_LOCK_KEY,))
            try:
                await conn.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
                )
                cur = await conn.execute("SELECT version FROM schema_migrations")
                applied = {row[0] for row in await cur.fetchall()}
                for name, sql in migration_files():
                    if name in applied:
                        continue
                    async with conn.transaction():
                        await conn.execute(sql.encode())
                        await conn.execute(
                            "INSERT INTO schema_migrations (version) VALUES (%s)", (name,)
                        )
            finally:
                await conn.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_LOCK_KEY,))

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _jsonb(value: Any) -> Any:
        return optional_import("psycopg.types.json", "postgres").Jsonb(value)

    @staticmethod
    def _aware(dt: datetime) -> datetime:
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)

    # ------------------------------------------------------------------ documents

    async def upsert_document(self, record: DocumentRecord) -> DocumentRecord:
        psycopg = optional_import("psycopg", "postgres")
        stored = record.model_copy(
            deep=True, update={"acl": sorted(set(record.acl)), "updated_at": utcnow()}
        )
        try:
            async with self.connection() as conn:
                await conn.execute(
                    f"""
                    INSERT INTO documents ({_DOC_COLUMNS})
                    VALUES (%(id)s, %(connector)s, %(source_system)s, %(source_id)s, %(title)s,
                            %(url)s, %(version)s, %(status)s, %(valid_from)s, %(valid_to)s,
                            %(owner)s, %(language)s, %(mime_type)s, %(content_hash)s,
                            %(raw_object_key)s, %(metadata)s, %(source_updated_at)s,
                            %(updated_at)s)
                    ON CONFLICT (id) DO UPDATE SET
                        connector = EXCLUDED.connector, source_system = EXCLUDED.source_system,
                        source_id = EXCLUDED.source_id, title = EXCLUDED.title,
                        url = EXCLUDED.url, version = EXCLUDED.version,
                        status = EXCLUDED.status, valid_from = EXCLUDED.valid_from,
                        valid_to = EXCLUDED.valid_to, owner = EXCLUDED.owner,
                        language = EXCLUDED.language, mime_type = EXCLUDED.mime_type,
                        content_hash = EXCLUDED.content_hash,
                        raw_object_key = EXCLUDED.raw_object_key, metadata = EXCLUDED.metadata,
                        source_updated_at = EXCLUDED.source_updated_at,
                        updated_at = EXCLUDED.updated_at
                    """,
                    {
                        **stored.model_dump(exclude={"acl", "metadata", "status"}),
                        "status": stored.status.value,
                        "metadata": self._jsonb(stored.metadata),
                    },
                )
                await conn.execute(
                    "DELETE FROM document_acl WHERE document_id = %s AND principal <> ALL(%s)",
                    (stored.id, stored.acl),
                )
                await conn.execute(
                    "INSERT INTO document_acl (document_id, principal) "
                    "SELECT %s, p FROM unnest(%s::text[]) AS p ON CONFLICT DO NOTHING",
                    (stored.id, stored.acl),
                )
        except psycopg.errors.UniqueViolation as exc:
            raise ConflictError(
                f"Document ({stored.source_system}, {stored.source_id}, {stored.version}) "
                "already exists under another id"
            ) from exc
        return stored

    async def _fetch_docs(self, where: str, params: Any, tail: str = "") -> list[DocumentRecord]:
        async with self.connection() as conn:
            cur = await conn.execute(f"{_DOC_SELECT} {where} {tail}", params)
            return [DocumentRecord.model_validate(r) for r in await cur.fetchall()]

    async def get_document(self, document_id: UUID) -> DocumentRecord | None:
        docs = await self._fetch_docs("WHERE d.id = %s", (document_id,))
        return docs[0] if docs else None

    async def get_document_by_source(
        self, source_system: str, source_id: str, version: str | None = None
    ) -> DocumentRecord | None:
        where = "WHERE d.source_system = %s AND d.source_id = %s AND "
        params: tuple[Any, ...] = (source_system, source_id)
        if version is None:
            where += "d.status <> 'deleted'"
        else:
            where += "d.version = %s"
            params += (version,)
        docs = await self._fetch_docs(
            where, params, "ORDER BY d.updated_at DESC, d.id DESC LIMIT 1"
        )
        return docs[0] if docs else None

    async def list_documents(
        self,
        connector: str | None = None,
        source_system: str | None = None,
        status: DocumentStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentRecord]:
        return await self._fetch_docs(
            "WHERE (%(connector)s::text IS NULL OR d.connector = %(connector)s) "
            "AND (%(source_system)s::text IS NULL OR d.source_system = %(source_system)s) "
            "AND (%(status)s::text IS NULL OR d.status = %(status)s)",
            {
                "connector": connector,
                "source_system": source_system,
                "status": status.value if status else None,
                "limit": limit,
                "offset": offset,
            },
            "ORDER BY d.updated_at DESC, d.id DESC LIMIT %(limit)s OFFSET %(offset)s",
        )

    async def list_source_ids(self, connector: str) -> dict[str, list[UUID]]:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT source_id, array_agg(id ORDER BY updated_at, id) AS ids "
                "FROM documents WHERE connector = %s GROUP BY source_id",
                (connector,),
            )
            return {r["source_id"]: list(r["ids"]) for r in await cur.fetchall()}

    async def set_document_status(self, document_id: UUID, status: DocumentStatus) -> None:
        async with self.connection() as conn:
            await conn.execute(
                "UPDATE documents SET status = %s WHERE id = %s",
                (DocumentStatus(status).value, document_id),
            )

    async def set_acl(self, document_id: UUID, principals: list[str]) -> None:
        acl = sorted(set(principals))
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM documents WHERE id = %s FOR UPDATE", (document_id,)
            )
            if await cur.fetchone() is None:
                return
            await conn.execute(
                "DELETE FROM document_acl WHERE document_id = %s AND principal <> ALL(%s)",
                (document_id, acl),
            )
            await conn.execute(
                "INSERT INTO document_acl (document_id, principal) "
                "SELECT %s, p FROM unnest(%s::text[]) AS p ON CONFLICT DO NOTHING",
                (document_id, acl),
            )

    async def delete_document(self, document_id: UUID) -> None:
        async with self.connection() as conn:
            await conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))

    async def can_access(self, document_id: UUID, principals: list[str]) -> bool:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT EXISTS (SELECT 1 FROM documents d JOIN document_acl a "
                "ON a.document_id = d.id WHERE d.id = %s AND d.status <> 'deleted' "
                "AND a.principal = ANY(%s)) AS ok",
                (document_id, list(principals)),
            )
            row = await cur.fetchone()
            return bool(row and row["ok"])

    # ------------------------------------------------------------------ chunks

    async def replace_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        psycopg = optional_import("psycopg", "postgres")
        params = [
            (
                c.id,
                document_id,
                c.chunk_index,
                c.content,
                c.embedding_text,
                c.section_path,
                c.page,
                c.token_count,
                c.kind,
                c.parent_id,
                self._jsonb(c.metadata),
            )
            for c in chunks
        ]
        try:
            async with self.connection() as conn:
                cur = await conn.execute(
                    "SELECT 1 FROM documents WHERE id = %s FOR SHARE", (document_id,)
                )
                if await cur.fetchone() is None:
                    raise NotFoundError(f"Document {document_id} does not exist")
                await conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
                if params:
                    async with conn.cursor() as cur:
                        await cur.executemany(
                            f"INSERT INTO chunks ({_CHUNK_COLUMNS}) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                            params,
                        )
        except psycopg.errors.UniqueViolation as exc:
            raise ConflictError("A chunk id is already used") from exc

    async def get_chunks(self, chunk_ids: Sequence[UUID]) -> list[Chunk]:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return []
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE id = ANY(%s)", (ids,)
            )
            by_id = {r["id"]: Chunk.model_validate(r) for r in await cur.fetchall()}
        return [by_id[i] for i in ids if i in by_id]

    async def get_document_chunks(self, document_id: UUID) -> list[Chunk]:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE document_id = %s "
                "ORDER BY chunk_index, id",
                (document_id,),
            )
            return [Chunk.model_validate(r) for r in await cur.fetchall()]

    # ------------------------------------------------------------------ sync state / failures

    async def get_cursor(self, connector: str) -> str | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT cursor FROM sync_state WHERE connector = %s", (connector,)
            )
            row = await cur.fetchone()
            return row["cursor"] if row else None

    async def set_cursor(self, connector: str, cursor: str | None) -> None:
        async with self.connection() as conn:
            await conn.execute(
                "INSERT INTO sync_state (connector, cursor, updated_at) VALUES (%s, %s, now()) "
                "ON CONFLICT (connector) DO UPDATE SET cursor = EXCLUDED.cursor, "
                "updated_at = EXCLUDED.updated_at",
                (connector, cursor),
            )

    async def record_failure(self, failure: IngestionFailure) -> None:
        async with self.connection() as conn:
            await conn.execute(
                "INSERT INTO ingestion_failures "
                "(id, connector, source_id, stage, error, attempts, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET stage = EXCLUDED.stage, error = EXCLUDED.error, "
                "attempts = EXCLUDED.attempts",
                (
                    failure.id,
                    failure.connector,
                    failure.source_id,
                    failure.stage,
                    failure.error,
                    failure.attempts,
                    self._aware(failure.created_at),
                ),
            )

    async def list_failures(
        self, connector: str | None = None, limit: int = 100
    ) -> list[IngestionFailure]:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT id, connector, source_id, stage, error, attempts, created_at "
                "FROM ingestion_failures WHERE (%(c)s::text IS NULL OR connector = %(c)s) "
                "ORDER BY created_at DESC, id DESC LIMIT %(limit)s",
                {"c": connector, "limit": limit},
            )
            return [IngestionFailure.model_validate(r) for r in await cur.fetchall()]

    async def clear_failures(self, connector: str, source_id: str | None = None) -> int:
        """Forget recorded failures of a connector (or of one source id). Returns rows deleted."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM ingestion_failures WHERE connector = %(c)s "
                "AND (%(s)s::text IS NULL OR source_id = %(s)s)",
                {"c": connector, "s": source_id},
            )
            return cur.rowcount

    # ------------------------------------------------------------------ conversations

    async def create_conversation(
        self, user_id: str, title: str | None = None
    ) -> ConversationRecord:
        conv = ConversationRecord(user_id=user_id, title=title)
        async with self.connection() as conn:
            await conn.execute(
                "INSERT INTO conversations (id, user_id, title, created_at) VALUES (%s, %s, %s, %s)",
                (conv.id, conv.user_id, conv.title, conv.created_at),
            )
        return conv

    async def get_conversation(self, conversation_id: UUID) -> ConversationRecord | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT id, user_id, title, created_at FROM conversations WHERE id = %s",
                (conversation_id,),
            )
            row = await cur.fetchone()
            return ConversationRecord.model_validate(row) if row else None

    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT id, user_id, title, created_at FROM conversations WHERE user_id = %s "
                "ORDER BY created_at DESC, id DESC LIMIT %s",
                (user_id, limit),
            )
            return [ConversationRecord.model_validate(r) for r in await cur.fetchall()]

    async def add_message(self, message: MessageRecord) -> MessageRecord:
        psycopg = optional_import("psycopg", "postgres")
        try:
            async with self.connection() as conn:
                await conn.execute(
                    f"INSERT INTO messages ({_MESSAGE_COLUMNS}) VALUES "
                    "(%s, %s, %s, %s, %s::uuid[], %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        message.id,
                        message.conversation_id,
                        message.role,
                        message.content,
                        list(message.retrieved_chunk_ids),
                        self._jsonb([c.model_dump(mode="json") for c in message.citations]),
                        message.model,
                        message.latency_ms,
                        message.tokens_in,
                        message.tokens_out,
                        message.feedback,
                        message.feedback_comment,
                        self._aware(message.created_at),
                    ),
                )
        except psycopg.errors.ForeignKeyViolation as exc:
            raise NotFoundError(f"Conversation {message.conversation_id} does not exist") from exc
        except psycopg.errors.UniqueViolation as exc:
            raise ConflictError(f"Message {message.id} already exists") from exc
        return message.model_copy(deep=True)

    async def get_message(self, message_id: UUID) -> MessageRecord | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_MESSAGE_COLUMNS} FROM messages WHERE id = %s", (message_id,)
            )
            row = await cur.fetchone()
            return MessageRecord.model_validate(row) if row else None

    async def get_messages(self, conversation_id: UUID) -> list[MessageRecord]:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {_MESSAGE_COLUMNS} FROM messages WHERE conversation_id = %s "
                "ORDER BY created_at, seq",
                (conversation_id,),
            )
            return [MessageRecord.model_validate(r) for r in await cur.fetchall()]

    async def set_feedback(self, user_id: str, feedback: Feedback) -> None:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM messages WHERE id = %s FOR UPDATE", (feedback.message_id,)
            )
            if await cur.fetchone() is None:
                raise NotFoundError(f"Message {feedback.message_id} does not exist")
            await conn.execute(
                "INSERT INTO feedback_events (id, message_id, user_id, kind, score, comment, "
                "chunk_id, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    uuid.uuid4(),
                    feedback.message_id,
                    user_id,
                    feedback.kind,
                    feedback.score,
                    feedback.comment,
                    feedback.chunk_id,
                    utcnow(),
                ),
            )
            if feedback.kind == "rating":
                await conn.execute(
                    "UPDATE messages SET feedback = %s, feedback_comment = %s WHERE id = %s",
                    (feedback.score, feedback.comment, feedback.message_id),
                )

    async def list_feedback(
        self, message_id: UUID | None = None, limit: int = 100
    ) -> list[Feedback]:
        """Feedback events (newest first), optionally for one message."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT message_id, score, comment, kind, chunk_id FROM feedback_events "
                "WHERE (%(m)s::uuid IS NULL OR message_id = %(m)s) "
                "ORDER BY created_at DESC, id DESC LIMIT %(limit)s",
                {"m": message_id, "limit": limit},
            )
            return [Feedback.model_validate(r) for r in await cur.fetchall()]

    async def delete_conversation(self, conversation_id: UUID, user_id: str) -> bool:
        async with self.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM conversations WHERE id = %s AND user_id = %s",
                (conversation_id, user_id),
            )
            return cur.rowcount > 0

    async def delete_user_data(self, user_id: str) -> int:
        """Delete conversations, messages and feedback of a user; pseudonymize the audit trail.

        Returns the number of rows deleted (conversations + messages + feedback events).
        """
        own_convs = "SELECT id FROM conversations WHERE user_id = %(u)s"
        params = {"u": user_id}
        async with self.connection() as conn:
            await conn.execute(
                "UPDATE messages SET feedback = NULL, feedback_comment = NULL WHERE id IN "
                "(SELECT message_id FROM feedback_events WHERE user_id = %(u)s AND kind = 'rating')",
                params,
            )
            total = 0
            for sql in (
                "DELETE FROM feedback_events WHERE user_id = %(u)s OR message_id IN "
                f"(SELECT id FROM messages WHERE conversation_id IN ({own_convs}))",
                f"DELETE FROM messages WHERE conversation_id IN ({own_convs})",
                "DELETE FROM conversations WHERE user_id = %(u)s",
            ):
                cur = await conn.execute(sql, params)
                total += cur.rowcount
            if self._pseudonymize_audit:
                await conn.execute(
                    "UPDATE audit_events SET user_id = %s WHERE user_id = %s",
                    (f"erased:{uuid.uuid4().hex}", user_id),
                )
            return total

    async def purge_conversations(self, older_than: datetime) -> int:
        """Delete conversations whose last activity (latest message, else creation) is older."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM conversations c WHERE GREATEST(c.created_at, "
                "(SELECT max(m.created_at) FROM messages m WHERE m.conversation_id = c.id)) < %s",
                (self._aware(older_than),),
            )
            return cur.rowcount

    # ------------------------------------------------------------------ audit

    async def audit(self, event: AuditEvent) -> None:
        async with self.connection() as conn:
            await conn.execute(
                "INSERT INTO audit_events (id, user_id, action, resource_ids, details, created_at) "
                "VALUES (%s, %s, %s, %s::text[], %s, %s)",
                (
                    event.id,
                    event.user_id,
                    event.action,
                    list(event.resource_ids),
                    self._jsonb(event.details),
                    self._aware(event.created_at),
                ),
            )

    async def list_audit_events(
        self, user_id: str | None = None, limit: int = 100
    ) -> list[AuditEvent]:
        """Audit events (newest first), optionally for one user."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT id, user_id, action, resource_ids, details, created_at FROM audit_events "
                "WHERE (%(u)s::text IS NULL OR user_id = %(u)s) "
                "ORDER BY created_at DESC, id DESC LIMIT %(limit)s",
                {"u": user_id, "limit": limit},
            )
            return [AuditEvent.model_validate(r) for r in await cur.fetchall()]
