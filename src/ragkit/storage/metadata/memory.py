"""In-memory metadata store with optional JSON persistence (zero-infra profile).

All state lives in plain JSON-able rows (``model_dump(mode="json")``) so that snapshots, copies
and cross-process merges are trivial. Semantics mirror the PostgreSQL store; both are checked by
the same contract tests.

Persistence (``persist_path``): the whole state is written atomically (tmp + ``os.replace``) after
mutations, debounced by ``debounce_ms`` (``0`` = after every mutation) and always on ``aclose``.
Several processes may share the file (``ragkit ingest`` + ``ragkit serve``): writes are serialized
with an ``flock`` and merge the rows this process touched into whatever is on disk, and reads
reload the file when another process changed it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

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

try:  # POSIX only; on other platforms concurrent writers are simply not serialized
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

_TABLES = (
    "documents",
    "chunks",
    "sync_state",
    "failures",
    "conversations",
    "messages",
    "feedback",
    "audit",
)
_FORMAT_VERSION = 1

Rows = dict[str, dict[str, dict[str, Any]]]


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _ts(row: dict[str, Any], field: str) -> datetime:
    return _aware(datetime.fromisoformat(row[field]))


def _norm_acl(principals: Sequence[str]) -> list[str]:
    return sorted(set(principals))


def _empty_rows() -> Rows:
    return {t: {} for t in _TABLES}


def _signature(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    if fcntl is None:  # pragma: no cover
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with open(lock_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _read_rows(path: Path) -> Rows | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise StorageError(f"Cannot read metadata snapshot {path}: {exc}") from exc
    rows = _empty_rows()
    for table, content in (data.get("tables") or {}).items():
        if table in rows:
            rows[table] = content
    return rows


def _write_rows(path: Path, rows: Rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    payload = json.dumps({"version": _FORMAT_VERSION, "tables": rows}, separators=(",", ":"))
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


@register("metadata_store", "memory")
class MemoryMetadataStore(MetadataStore):
    """Dict-based metadata store; ``persist_path`` enables a shared JSON snapshot.

    Options: ``persist_path`` (JSON file, default: purely in memory), ``debounce_ms`` (flush
    delay, default 250), ``pseudonymize_audit`` (GDPR erasure keeps audit rows but replaces the
    user id by a random token, default true).
    """

    def __init__(
        self,
        persist_path: str | os.PathLike[str] | None = None,
        debounce_ms: int = 250,
        pseudonymize_audit: bool = True,
    ):
        self._path = Path(persist_path) if persist_path else None
        self._debounce = max(0, debounce_ms) / 1000
        self._pseudonymize_audit = pseudonymize_audit
        self._lock = asyncio.Lock()
        self._rows: Rows = _empty_rows()
        self._put_keys: dict[str, set[str]] = defaultdict(set)
        self._del_keys: dict[str, set[str]] = defaultdict(set)
        self._chunks_by_doc: dict[str, set[str]] = defaultdict(set)
        self._messages_by_conv: dict[str, dict[str, None]] = defaultdict(dict)
        self._sig: tuple[int, int, int] | None = None
        self._flush_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ lifecycle / persistence

    async def startup(self) -> None:
        if self._path:
            async with self._lock:
                await asyncio.to_thread(self._reload)

    async def aclose(self) -> None:
        task, self._flush_task = self._flush_task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._path:
            async with self._lock:
                if self._has_pending():
                    await asyncio.to_thread(self._flush_sync)

    async def migrate(self) -> None:
        return None

    def _has_pending(self) -> bool:
        return any(self._put_keys.values()) or any(self._del_keys.values())

    def _reindex(self) -> None:
        self._chunks_by_doc = defaultdict(set)
        self._messages_by_conv = defaultdict(dict)
        for key, row in self._rows["chunks"].items():
            self._chunks_by_doc[row["document_id"]].add(key)
        for key, row in self._rows["messages"].items():
            self._messages_by_conv[row["conversation_id"]][key] = None

    def _reload(self) -> None:
        assert self._path is not None
        rows = _read_rows(self._path)
        self._rows = rows if rows is not None else _empty_rows()
        self._sig = _signature(self._path)
        self._reindex()

    def _flush_sync(self) -> None:
        """Merge pending changes into the file. Runs in a thread, caller holds ``self._lock``."""
        assert self._path is not None
        with _file_lock(self._path):
            if not self._has_pending():
                return
            if _signature(self._path) != self._sig:
                external = _read_rows(self._path)
                if external is not None:
                    self._merge(external)
            _write_rows(self._path, self._rows)
            self._sig = _signature(self._path)
            self._put_keys.clear()
            self._del_keys.clear()

    def _merge(self, external: Rows) -> None:
        for table in _TABLES:
            base = external[table]
            for key in self._put_keys.get(table, ()):
                if key in self._rows[table]:
                    base[key] = self._rows[table][key]
            for key in self._del_keys.get(table, ()):
                base.pop(key, None)
        # Re-apply FK cascades for rows deleted by the other process.
        external["chunks"] = {
            k: r for k, r in external["chunks"].items() if r["document_id"] in external["documents"]
        }
        external["messages"] = {
            k: r
            for k, r in external["messages"].items()
            if r["conversation_id"] in external["conversations"]
        }
        external["feedback"] = {
            k: r for k, r in external["feedback"].items() if r["message_id"] in external["messages"]
        }
        self._rows = external
        self._reindex()

    async def _refresh(self) -> None:
        if self._path is None or self._has_pending():
            return
        if _signature(self._path) != self._sig:
            await asyncio.to_thread(self._reload)

    async def _touch(self) -> None:
        if self._path is None or not self._has_pending():
            return
        if self._debounce == 0:
            await asyncio.to_thread(self._flush_sync)
        elif self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.create_task(self._debounced_flush())

    async def _debounced_flush(self) -> None:
        await asyncio.sleep(self._debounce)
        try:
            async with self._lock:
                await asyncio.to_thread(self._flush_sync)
        except Exception:
            log.exception("Could not persist metadata snapshot to %s", self._path)

    @asynccontextmanager
    async def _op(self, write: bool = False) -> AsyncIterator[None]:
        async with self._lock:
            await self._refresh()
            yield
            if write:
                await self._touch()

    # ------------------------------------------------------------------ row helpers

    def _put(self, table: str, key: str, row: dict[str, Any]) -> None:
        self._rows[table][key] = row
        self._put_keys[table].add(key)
        self._del_keys[table].discard(key)
        if table == "chunks":
            self._chunks_by_doc[row["document_id"]].add(key)
        elif table == "messages":
            self._messages_by_conv[row["conversation_id"]][key] = None

    def _del(self, table: str, key: str) -> bool:
        row = self._rows[table].pop(key, None)
        if row is None:
            return False
        self._del_keys[table].add(key)
        self._put_keys[table].discard(key)
        if table == "chunks":
            self._chunks_by_doc[row["document_id"]].discard(key)
        elif table == "messages":
            self._messages_by_conv[row["conversation_id"]].pop(key, None)
        return True

    def _delete_chunks_of(self, document_id: str) -> int:
        return sum(self._del("chunks", k) for k in list(self._chunks_by_doc.get(document_id, ())))

    def _delete_conversation(self, conversation_id: str, with_feedback: bool = True) -> int:
        """Cascade: feedback events -> messages -> conversation. Returns rows deleted."""
        count = 0
        for mid in list(self._messages_by_conv.get(conversation_id, ())):
            if with_feedback:
                for fk, fr in list(self._rows["feedback"].items()):
                    if fr["message_id"] == mid:
                        count += self._del("feedback", fk)
            count += self._del("messages", mid)
        count += self._del("conversations", conversation_id)
        return count

    # ------------------------------------------------------------------ documents

    async def upsert_document(self, record: DocumentRecord) -> DocumentRecord:
        stored = record.model_copy(
            deep=True, update={"acl": _norm_acl(record.acl), "updated_at": utcnow()}
        )
        async with self._op(write=True):
            for row in self._rows["documents"].values():
                if (
                    row["id"] != str(stored.id)
                    and row["source_system"] == stored.source_system
                    and row["source_id"] == stored.source_id
                    and row["version"] == stored.version
                ):
                    raise ConflictError(
                        f"Document ({stored.source_system}, {stored.source_id}, {stored.version}) "
                        f"already exists with id {row['id']}"
                    )
            self._put("documents", str(stored.id), stored.model_dump(mode="json"))
        return stored.model_copy(deep=True)

    def _doc(self, row: dict[str, Any] | None) -> DocumentRecord | None:
        return DocumentRecord.model_validate(row) if row is not None else None

    async def get_document(self, document_id: UUID) -> DocumentRecord | None:
        async with self._op():
            return self._doc(self._rows["documents"].get(str(document_id)))

    async def get_document_by_source(
        self, source_system: str, source_id: str, version: str | None = None
    ) -> DocumentRecord | None:
        async with self._op():
            candidates = [
                r
                for r in self._rows["documents"].values()
                if r["source_system"] == source_system
                and r["source_id"] == source_id
                and (
                    r["version"] == version
                    if version is not None
                    else r["status"] != DocumentStatus.DELETED
                )
            ]
            if not candidates:
                return None
            best = max(candidates, key=lambda r: (_ts(r, "updated_at"), r["id"]))
            return self._doc(best)

    async def list_documents(
        self,
        connector: str | None = None,
        source_system: str | None = None,
        status: DocumentStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentRecord]:
        async with self._op():
            rows = [
                r
                for r in self._rows["documents"].values()
                if (connector is None or r["connector"] == connector)
                and (source_system is None or r["source_system"] == source_system)
                and (status is None or r["status"] == status.value)
            ]
            rows.sort(key=lambda r: (_ts(r, "updated_at"), r["id"]), reverse=True)
            return [DocumentRecord.model_validate(r) for r in rows[offset : offset + limit]]

    async def list_source_ids(self, connector: str) -> dict[str, list[UUID]]:
        async with self._op():
            rows = [r for r in self._rows["documents"].values() if r["connector"] == connector]
            rows.sort(key=lambda r: (_ts(r, "updated_at"), r["id"]))
            out: dict[str, list[UUID]] = {}
            for r in rows:
                out.setdefault(r["source_id"], []).append(UUID(r["id"]))
            return out

    async def set_document_status(self, document_id: UUID, status: DocumentStatus) -> None:
        async with self._op(write=True):
            row = self._rows["documents"].get(str(document_id))
            if row is not None:
                self._put("documents", row["id"], {**row, "status": DocumentStatus(status).value})

    async def set_acl(self, document_id: UUID, principals: list[str]) -> None:
        async with self._op(write=True):
            row = self._rows["documents"].get(str(document_id))
            if row is not None:
                self._put("documents", row["id"], {**row, "acl": _norm_acl(principals)})

    async def delete_document(self, document_id: UUID) -> None:
        async with self._op(write=True):
            key = str(document_id)
            self._delete_chunks_of(key)
            self._del("documents", key)

    async def can_access(self, document_id: UUID, principals: list[str]) -> bool:
        async with self._op():
            row = self._rows["documents"].get(str(document_id))
            if row is None or row["status"] == DocumentStatus.DELETED:
                return False
            return bool(set(row["acl"]) & set(principals))

    # ------------------------------------------------------------------ chunks

    async def replace_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        async with self._op(write=True):
            doc_key = str(document_id)
            if doc_key not in self._rows["documents"]:
                raise NotFoundError(f"Document {document_id} does not exist")
            seen: set[str] = set()
            for chunk in chunks:
                key = str(chunk.id)
                existing = self._rows["chunks"].get(key)
                if key in seen or (existing is not None and existing["document_id"] != doc_key):
                    raise ConflictError(f"Chunk id {key} is already used")
                seen.add(key)
            self._delete_chunks_of(doc_key)
            for chunk in chunks:
                row = chunk.model_copy(update={"document_id": document_id}).model_dump(mode="json")
                self._put("chunks", row["id"], row)

    async def get_chunks(self, chunk_ids: Sequence[UUID]) -> list[Chunk]:
        async with self._op():
            out: list[Chunk] = []
            for key in dict.fromkeys(str(i) for i in chunk_ids):
                row = self._rows["chunks"].get(key)
                if row is not None:
                    out.append(Chunk.model_validate(row))
            return out

    async def get_document_chunks(self, document_id: UUID) -> list[Chunk]:
        async with self._op():
            rows = [self._rows["chunks"][k] for k in self._chunks_by_doc.get(str(document_id), ())]
            rows.sort(key=lambda r: (r["chunk_index"], r["id"]))
            return [Chunk.model_validate(r) for r in rows]

    # ------------------------------------------------------------------ sync state / failures

    async def get_cursor(self, connector: str) -> str | None:
        async with self._op():
            row = self._rows["sync_state"].get(connector)
            return row["cursor"] if row else None

    async def set_cursor(self, connector: str, cursor: str | None) -> None:
        async with self._op(write=True):
            row = {"connector": connector, "cursor": cursor, "updated_at": utcnow().isoformat()}
            self._put("sync_state", connector, row)

    async def record_failure(self, failure: IngestionFailure) -> None:
        async with self._op(write=True):
            self._put("failures", str(failure.id), failure.model_dump(mode="json"))

    async def list_failures(
        self, connector: str | None = None, limit: int = 100
    ) -> list[IngestionFailure]:
        async with self._op():
            rows = [
                r
                for r in self._rows["failures"].values()
                if connector is None or r["connector"] == connector
            ]
            rows.sort(key=lambda r: (_ts(r, "created_at"), r["id"]), reverse=True)
            return [IngestionFailure.model_validate(r) for r in rows[:limit]]

    async def clear_failures(self, connector: str, source_id: str | None = None) -> int:
        """Forget recorded failures of a connector (or of one source id). Returns rows deleted."""
        async with self._op(write=True):
            keys = [
                k
                for k, r in self._rows["failures"].items()
                if r["connector"] == connector
                and (source_id is None or r["source_id"] == source_id)
            ]
            return sum(self._del("failures", k) for k in keys)

    # ------------------------------------------------------------------ conversations

    async def create_conversation(
        self, user_id: str, title: str | None = None
    ) -> ConversationRecord:
        conv = ConversationRecord(user_id=user_id, title=title)
        async with self._op(write=True):
            self._put("conversations", str(conv.id), conv.model_dump(mode="json"))
        return conv

    async def get_conversation(self, conversation_id: UUID) -> ConversationRecord | None:
        async with self._op():
            row = self._rows["conversations"].get(str(conversation_id))
            return ConversationRecord.model_validate(row) if row else None

    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]:
        async with self._op():
            rows = [r for r in self._rows["conversations"].values() if r["user_id"] == user_id]
            rows.sort(key=lambda r: (_ts(r, "created_at"), r["id"]), reverse=True)
            return [ConversationRecord.model_validate(r) for r in rows[:limit]]

    async def add_message(self, message: MessageRecord) -> MessageRecord:
        async with self._op(write=True):
            if str(message.conversation_id) not in self._rows["conversations"]:
                raise NotFoundError(f"Conversation {message.conversation_id} does not exist")
            if str(message.id) in self._rows["messages"]:
                raise ConflictError(f"Message {message.id} already exists")
            self._put("messages", str(message.id), message.model_dump(mode="json"))
        return message.model_copy(deep=True)

    async def get_message(self, message_id: UUID) -> MessageRecord | None:
        async with self._op():
            row = self._rows["messages"].get(str(message_id))
            return MessageRecord.model_validate(row) if row else None

    async def get_messages(self, conversation_id: UUID) -> list[MessageRecord]:
        async with self._op():
            # Stable sort: messages sharing a timestamp keep their insertion order.
            rows = [
                self._rows["messages"][k]
                for k in self._messages_by_conv.get(str(conversation_id), ())
            ]
            rows.sort(key=lambda r: _ts(r, "created_at"))
            return [MessageRecord.model_validate(r) for r in rows]

    async def set_feedback(self, user_id: str, feedback: Feedback) -> None:
        async with self._op(write=True):
            key = str(feedback.message_id)
            message = self._rows["messages"].get(key)
            if message is None:
                raise NotFoundError(f"Message {key} does not exist")
            event: dict[str, Any] = {
                "id": str(uuid.uuid4()),
                "message_id": key,
                "user_id": user_id,
                "kind": feedback.kind,
                "score": feedback.score,
                "comment": feedback.comment,
                "chunk_id": str(feedback.chunk_id) if feedback.chunk_id else None,
                "created_at": utcnow().isoformat(),
            }
            self._put("feedback", str(event["id"]), event)
            if feedback.kind == "rating":
                self._put(
                    "messages",
                    key,
                    {**message, "feedback": feedback.score, "feedback_comment": feedback.comment},
                )

    async def list_feedback(
        self, message_id: UUID | None = None, limit: int = 100
    ) -> list[Feedback]:
        """Feedback events (newest first), optionally for one message."""
        async with self._op():
            rows = [
                r
                for r in self._rows["feedback"].values()
                if message_id is None or r["message_id"] == str(message_id)
            ]
            rows.sort(key=lambda r: (_ts(r, "created_at"), r["id"]), reverse=True)
            return [
                Feedback(
                    message_id=r["message_id"],
                    score=r["score"],
                    comment=r["comment"],
                    kind=r["kind"],
                    chunk_id=r["chunk_id"],
                )
                for r in rows[:limit]
            ]

    async def delete_conversation(self, conversation_id: UUID, user_id: str) -> bool:
        async with self._op(write=True):
            row = self._rows["conversations"].get(str(conversation_id))
            if row is None or row["user_id"] != user_id:
                return False
            self._delete_conversation(str(conversation_id))
            return True

    async def delete_user_data(self, user_id: str) -> int:
        """Delete conversations, messages and feedback of a user; pseudonymize the audit trail.

        Returns the number of rows deleted (conversations + messages + feedback events).
        """
        async with self._op(write=True):
            count = 0
            for fr in self._rows["feedback"].values():
                message = self._rows["messages"].get(fr["message_id"])
                if fr["user_id"] == user_id and fr["kind"] == "rating" and message:
                    self._put(
                        "messages",
                        message["id"],
                        {**message, "feedback": None, "feedback_comment": None},
                    )
            for cid in [
                k for k, r in self._rows["conversations"].items() if r["user_id"] == user_id
            ]:
                count += self._delete_conversation(cid)
            for fk in [k for k, r in self._rows["feedback"].items() if r["user_id"] == user_id]:
                count += self._del("feedback", fk)
            if self._pseudonymize_audit:
                token = f"erased:{uuid.uuid4().hex}"
                for key, row in list(self._rows["audit"].items()):
                    if row["user_id"] == user_id:
                        self._put("audit", key, {**row, "user_id": token})
            return count

    async def purge_conversations(self, older_than: datetime) -> int:
        """Delete conversations whose last activity (latest message, else creation) is older."""
        cutoff = _aware(older_than)
        async with self._op(write=True):
            purged = 0
            for cid, row in list(self._rows["conversations"].items()):
                activity = max(
                    [_ts(row, "created_at")]
                    + [
                        _ts(self._rows["messages"][m], "created_at")
                        for m in self._messages_by_conv.get(cid, ())
                    ]
                )
                if activity < cutoff:
                    self._delete_conversation(cid)
                    purged += 1
            return purged

    # ------------------------------------------------------------------ audit

    async def audit(self, event: AuditEvent) -> None:
        async with self._op(write=True):
            self._put("audit", str(event.id), event.model_dump(mode="json"))

    async def list_audit_events(
        self, user_id: str | None = None, limit: int = 100
    ) -> list[AuditEvent]:
        """Audit events (newest first), optionally for one user."""
        async with self._op():
            rows = [
                r
                for r in self._rows["audit"].values()
                if user_id is None or r["user_id"] == user_id
            ]
            rows.sort(key=lambda r: (_ts(r, "created_at"), r["id"]), reverse=True)
            return [AuditEvent.model_validate(r) for r in rows[:limit]]
