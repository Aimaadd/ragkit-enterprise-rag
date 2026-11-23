"""MetadataStore contract suite: every implementation must pass the same tests."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from ragkit.core.interfaces import MetadataStore
from ragkit.core.models import (
    AuditEvent,
    Chunk,
    Citation,
    DocumentRecord,
    DocumentStatus,
    Feedback,
    IngestionFailure,
    MessageRecord,
)
from ragkit.storage.errors import ConflictError, NotFoundError
from ragkit.storage.metadata.memory import MemoryMetadataStore
from ragkit.storage.retention import apply_retention


@pytest.fixture(
    params=[
        "memory",
        "memory_persisted",
        pytest.param("postgres", marks=pytest.mark.integration),
    ]
)
async def store(request, tmp_path: Path) -> AsyncIterator[MetadataStore]:
    if request.param == "memory":
        s: MetadataStore = MemoryMetadataStore()
    elif request.param == "memory_persisted":
        s = MemoryMetadataStore(persist_path=tmp_path / "meta.json", debounce_ms=0)
    else:
        from ragkit.storage.metadata.postgres import PostgresMetadataStore

        s = PostgresMetadataStore(dsn=request.getfixturevalue("pg_dsn"))
    await s.startup()
    await s.migrate()
    if request.param == "postgres":
        async with s.connection() as conn:  # type: ignore[attr-defined]
            await conn.execute(
                "TRUNCATE documents, conversations, sync_state, ingestion_failures, "
                "audit_events CASCADE"
            )
    yield s
    await s.aclose()


def make_doc(source_id: str = "a", **kw) -> DocumentRecord:
    defaults = dict(
        connector="fs",
        source_system="filesystem",
        source_id=source_id,
        title=f"Doc {source_id}",
        content_hash="h-" + source_id,
        raw_object_key=f"raw/{source_id}",
        acl=["group:hr"],
    )
    return DocumentRecord(**{**defaults, **kw})


def make_chunks(doc_id: uuid.UUID, n: int = 3) -> list[Chunk]:
    return [
        Chunk(
            document_id=doc_id,
            chunk_index=i,
            content=f"content {i}",
            embedding_text=f"embed {i}" if i % 2 else None,
            section_path="A > B",
            page=i + 1,
            token_count=10 + i,
            metadata={"i": i, "nested": {"x": [1, 2]}},
        )
        for i in range(n)
    ]


# --------------------------------------------------------------------------- documents


async def test_upsert_and_get_roundtrip(store: MetadataStore):
    doc = make_doc(
        version="v1",
        valid_from=date(2024, 1, 1),
        valid_to=date(2025, 1, 1),
        owner="alice",
        language="fr",
        mime_type="application/pdf",
        url="https://x/y",
        metadata={"tags": ["a", "b"], "n": 1},
        source_updated_at=datetime(2024, 5, 1, 12, 0, tzinfo=UTC),
        acl=["user:b", "group:hr", "group:hr"],
    )
    saved = await store.upsert_document(doc)
    assert saved.acl == ["group:hr", "user:b"]
    got = await store.get_document(doc.id)
    assert got is not None
    assert got.model_dump() == saved.model_dump()
    assert got.metadata == {"tags": ["a", "b"], "n": 1}
    assert got.valid_from == date(2024, 1, 1)
    assert got.source_updated_at == datetime(2024, 5, 1, 12, 0, tzinfo=UTC)
    assert await store.get_document(uuid.uuid4()) is None


async def test_upsert_updates_in_place_and_syncs_acl(store: MetadataStore):
    doc = make_doc(acl=["group:hr", "group:it"])
    first = await store.upsert_document(doc)
    updated = doc.model_copy(update={"title": "New title", "acl": ["group:it", "public"]})
    second = await store.upsert_document(updated)
    assert second.updated_at >= first.updated_at
    got = await store.get_document(doc.id)
    assert got and got.title == "New title"
    assert got.acl == ["group:it", "public"]
    assert len(await store.list_documents()) == 1
    await store.upsert_document(doc.model_copy(update={"acl": []}))
    got = await store.get_document(doc.id)
    assert got and got.acl == []


async def test_upsert_natural_key_conflict(store: MetadataStore):
    await store.upsert_document(make_doc("a", version="v1"))
    with pytest.raises(ConflictError):
        await store.upsert_document(make_doc("a", version="v1"))
    await store.upsert_document(make_doc("a", version="v2"))
    # NULL versions also collide with each other
    await store.upsert_document(make_doc("b"))
    with pytest.raises(ConflictError):
        await store.upsert_document(make_doc("b"))


async def test_get_document_by_source_latest_and_version(store: MetadataStore):
    v1 = await store.upsert_document(make_doc("a", version="v1"))
    v2 = await store.upsert_document(make_doc("a", version="v2"))
    latest = await store.get_document_by_source("filesystem", "a")
    assert latest and latest.id == v2.id
    exact = await store.get_document_by_source("filesystem", "a", "v1")
    assert exact and exact.id == v1.id
    assert await store.get_document_by_source("filesystem", "a", "v9") is None
    assert await store.get_document_by_source("other", "a") is None

    # re-upserting v1 makes it the most recently updated one
    await store.upsert_document(v1)
    latest = await store.get_document_by_source("filesystem", "a")
    assert latest and latest.id == v1.id

    # deleted records are skipped for "latest" but reachable by explicit version
    await store.set_document_status(v1.id, DocumentStatus.DELETED)
    latest = await store.get_document_by_source("filesystem", "a")
    assert latest and latest.id == v2.id
    exact = await store.get_document_by_source("filesystem", "a", "v1")
    assert exact and exact.status is DocumentStatus.DELETED
    await store.set_document_status(v2.id, DocumentStatus.DELETED)
    assert await store.get_document_by_source("filesystem", "a") is None


async def test_status_and_acl_changes_do_not_reorder_versions(store: MetadataStore):
    v1 = await store.upsert_document(make_doc("a", version="v1"))
    v2 = await store.upsert_document(make_doc("a", version="v2"))
    await store.set_document_status(v1.id, DocumentStatus.OBSOLETE)
    await store.set_acl(v1.id, ["public"])
    latest = await store.get_document_by_source("filesystem", "a")
    assert latest and latest.id == v2.id


async def test_list_documents_filters_and_pagination(store: MetadataStore):
    d1 = await store.upsert_document(make_doc("1", connector="c1"))
    d2 = await store.upsert_document(make_doc("2", connector="c1", source_system="wiki"))
    d3 = await store.upsert_document(make_doc("3", connector="c2", status=DocumentStatus.OBSOLETE))
    ids = lambda docs: [d.id for d in docs]  # noqa: E731
    assert ids(await store.list_documents()) == [d3.id, d2.id, d1.id]  # newest first
    assert set(ids(await store.list_documents(connector="c1"))) == {d1.id, d2.id}
    assert ids(await store.list_documents(source_system="wiki")) == [d2.id]
    assert ids(await store.list_documents(status=DocumentStatus.OBSOLETE)) == [d3.id]
    assert ids(await store.list_documents(limit=1)) == [d3.id]
    assert ids(await store.list_documents(limit=5, offset=2)) == [d1.id]
    assert await store.list_documents(connector="nope") == []


async def test_list_source_ids_returns_all_versions(store: MetadataStore):
    a1 = await store.upsert_document(make_doc("a", version="v1"))
    a2 = await store.upsert_document(make_doc("a", version="v2"))
    b = await store.upsert_document(make_doc("b"))
    await store.upsert_document(make_doc("c", connector="other"))
    await store.set_document_status(a1.id, DocumentStatus.OBSOLETE)
    mapping = await store.list_source_ids("fs")
    assert set(mapping) == {"a", "b"}
    assert set(mapping["a"]) == {a1.id, a2.id}
    assert mapping["b"] == [b.id]
    assert await store.list_source_ids("none") == {}


async def test_set_status_and_acl(store: MetadataStore):
    doc = await store.upsert_document(make_doc())
    await store.set_document_status(doc.id, DocumentStatus.OBSOLETE)
    await store.set_acl(doc.id, ["public", "user:z", "public"])
    got = await store.get_document(doc.id)
    assert got and got.status is DocumentStatus.OBSOLETE
    assert got.acl == ["public", "user:z"]
    await store.set_acl(doc.id, [])
    got = await store.get_document(doc.id)
    assert got and got.acl == []
    # unknown documents are ignored
    await store.set_document_status(uuid.uuid4(), DocumentStatus.DELETED)
    await store.set_acl(uuid.uuid4(), ["public"])


async def test_can_access(store: MetadataStore):
    doc = await store.upsert_document(make_doc(acl=["group:hr", "user:alice"]))
    assert await store.can_access(doc.id, ["group:hr"])
    assert await store.can_access(doc.id, ["public", "user:alice", "group:x"])
    assert not await store.can_access(doc.id, ["group:it", "public"])
    assert not await store.can_access(doc.id, [])
    assert not await store.can_access(uuid.uuid4(), ["group:hr"])
    await store.set_document_status(doc.id, DocumentStatus.OBSOLETE)
    assert await store.can_access(doc.id, ["group:hr"])
    await store.set_document_status(doc.id, DocumentStatus.DELETED)
    assert not await store.can_access(doc.id, ["group:hr"])
    empty = await store.upsert_document(make_doc("e", acl=[]))
    assert not await store.can_access(empty.id, ["public", "group:hr"])


async def test_delete_document_cascades(store: MetadataStore):
    doc = await store.upsert_document(make_doc())
    other = await store.upsert_document(make_doc("other"))
    chunks = make_chunks(doc.id)
    await store.replace_chunks(doc.id, chunks)
    await store.replace_chunks(other.id, make_chunks(other.id, 1))
    await store.delete_document(doc.id)
    assert await store.get_document(doc.id) is None
    assert await store.get_document_chunks(doc.id) == []
    assert await store.get_chunks([c.id for c in chunks]) == []
    assert not await store.can_access(doc.id, ["group:hr"])
    assert len(await store.get_document_chunks(other.id)) == 1
    await store.delete_document(doc.id)  # idempotent


# --------------------------------------------------------------------------- chunks


async def test_replace_chunks_roundtrip_and_replace(store: MetadataStore):
    doc = await store.upsert_document(make_doc())
    chunks = make_chunks(doc.id)
    chunks.append(
        Chunk(
            document_id=doc.id,
            chunk_index=1,
            content="q?",
            kind="question",
            parent_id=chunks[1].id,
        )
    )
    await store.replace_chunks(doc.id, chunks)
    got = await store.get_document_chunks(doc.id)
    assert [c.chunk_index for c in got] == [0, 1, 1, 2]
    by_id = {c.id: c for c in got}
    for c in chunks:
        assert by_id[c.id].model_dump() == c.model_dump()

    new = make_chunks(doc.id, 2)
    await store.replace_chunks(doc.id, new)
    assert {c.id for c in await store.get_document_chunks(doc.id)} == {c.id for c in new}
    assert await store.get_chunks([chunks[0].id]) == []
    await store.replace_chunks(doc.id, [])
    assert await store.get_document_chunks(doc.id) == []


async def test_get_chunks_keeps_request_order_and_skips_missing(store: MetadataStore):
    doc = await store.upsert_document(make_doc())
    chunks = make_chunks(doc.id, 4)
    await store.replace_chunks(doc.id, chunks)
    wanted = [chunks[3].id, uuid.uuid4(), chunks[0].id, chunks[3].id]
    got = await store.get_chunks(wanted)
    assert [c.id for c in got] == [chunks[3].id, chunks[0].id]
    assert await store.get_chunks([]) == []


async def test_replace_chunks_errors(store: MetadataStore):
    unknown = uuid.uuid4()
    with pytest.raises(NotFoundError):
        await store.replace_chunks(unknown, [])
    with pytest.raises(NotFoundError):
        await store.replace_chunks(
            unknown, [Chunk(document_id=unknown, chunk_index=0, content="x")]
        )
    a = await store.upsert_document(make_doc("a"))
    b = await store.upsert_document(make_doc("b"))
    ca = make_chunks(a.id, 1)
    await store.replace_chunks(a.id, ca)
    stolen = Chunk(id=ca[0].id, document_id=b.id, chunk_index=0, content="x")
    with pytest.raises(ConflictError):
        await store.replace_chunks(b.id, [stolen])
    dup = make_chunks(b.id, 1) * 2
    with pytest.raises(ConflictError):
        await store.replace_chunks(b.id, dup)
    # failed replace leaves the previous chunks untouched
    assert len(await store.get_document_chunks(a.id)) == 1


# --------------------------------------------------------------------------- sync state


async def test_cursors(store: MetadataStore):
    assert await store.get_cursor("fs") is None
    await store.set_cursor("fs", "c1")
    await store.set_cursor("other", "z")
    await store.set_cursor("fs", "c2")
    assert await store.get_cursor("fs") == "c2"
    await store.set_cursor("fs", None)
    assert await store.get_cursor("fs") is None
    assert await store.get_cursor("other") == "z"


async def test_failures(store: MetadataStore):
    f1 = IngestionFailure(connector="fs", source_id="a", stage="parse", error="boom")
    f2 = IngestionFailure(connector="fs", source_id="b", stage="embed", error="bang")
    f3 = IngestionFailure(connector="other", source_id="c", stage="fetch", error="x")
    for f in (f1, f2, f3):
        await store.record_failure(f)
    await store.record_failure(f1.model_copy(update={"attempts": 3, "error": "boom again"}))
    all_ = await store.list_failures()
    assert [f.id for f in all_] == [f3.id, f2.id, f1.id]
    assert next(f for f in all_ if f.id == f1.id).attempts == 3
    assert {f.id for f in await store.list_failures("fs")} == {f1.id, f2.id}
    assert len(await store.list_failures(limit=1)) == 1
    assert await store.clear_failures("fs", "a") == 1  # type: ignore[attr-defined]
    assert await store.clear_failures("fs") == 1  # type: ignore[attr-defined]
    assert [f.id for f in await store.list_failures()] == [f3.id]


# --------------------------------------------------------------------------- conversations


async def test_conversations(store: MetadataStore):
    c1 = await store.create_conversation("alice", "first")
    c2 = await store.create_conversation("alice")
    await store.create_conversation("bob")
    assert c2.title is None
    got = await store.get_conversation(c1.id)
    assert got and got.model_dump() == c1.model_dump()
    assert await store.get_conversation(uuid.uuid4()) is None
    assert [c.id for c in await store.list_conversations("alice")] == [c2.id, c1.id]
    assert len(await store.list_conversations("alice", limit=1)) == 1
    assert await store.list_conversations("nobody") == []


async def test_messages(store: MetadataStore):
    conv = await store.create_conversation("alice")
    chunk_id, doc_id = uuid.uuid4(), uuid.uuid4()
    now = datetime.now(UTC)
    user_msg = MessageRecord(conversation_id=conv.id, role="user", content="q?", created_at=now)
    assistant = MessageRecord(
        conversation_id=conv.id,
        role="assistant",
        content="a [1]",
        retrieved_chunk_ids=[chunk_id],
        citations=[Citation(index=1, chunk_id=chunk_id, document_id=doc_id, title="T", page=2)],
        model="m",
        latency_ms=12,
        tokens_in=3,
        tokens_out=4,
        created_at=now,  # same instant: insertion order must win
    )
    await store.add_message(assistant)
    await store.add_message(user_msg)
    msgs = await store.get_messages(conv.id)
    assert [m.id for m in msgs] == [assistant.id, user_msg.id]
    assert msgs[0].model_dump() == assistant.model_dump()
    got = await store.get_message(assistant.id)
    assert got and got.citations[0].title == "T"
    assert await store.get_message(uuid.uuid4()) is None
    assert await store.get_messages(uuid.uuid4()) == []
    with pytest.raises(NotFoundError):
        await store.add_message(
            MessageRecord(conversation_id=uuid.uuid4(), role="user", content="x")
        )
    with pytest.raises(ConflictError):
        await store.add_message(user_msg)


async def test_feedback(store: MetadataStore):
    conv = await store.create_conversation("alice")
    msg = await store.add_message(
        MessageRecord(conversation_id=conv.id, role="assistant", content="a")
    )
    await store.set_feedback("alice", Feedback(message_id=msg.id, score=-1, comment="wrong"))
    got = await store.get_message(msg.id)
    assert got and (got.feedback, got.feedback_comment) == (-1, "wrong")
    await store.set_feedback("alice", Feedback(message_id=msg.id, score=1))
    got = await store.get_message(msg.id)
    assert got and (got.feedback, got.feedback_comment) == (1, None)

    chunk_id = uuid.uuid4()
    await store.set_feedback(
        "alice",
        Feedback(message_id=msg.id, kind="obsolete_source", chunk_id=chunk_id, comment="old"),
    )
    got = await store.get_message(msg.id)
    assert got and got.feedback == 1  # only ratings touch the message
    events = await store.list_feedback(msg.id)  # type: ignore[attr-defined]
    assert [e.kind for e in events] == ["obsolete_source", "rating", "rating"]
    assert events[0].chunk_id == chunk_id

    with pytest.raises(NotFoundError):
        await store.set_feedback("alice", Feedback(message_id=uuid.uuid4(), score=1))


async def _conversation_with_message(store: MetadataStore, user: str):
    conv = await store.create_conversation(user)
    msg = await store.add_message(
        MessageRecord(conversation_id=conv.id, role="assistant", content=f"for {user}")
    )
    return conv, msg


async def test_delete_user_data(store: MetadataStore):
    conv_a, msg_a = await _conversation_with_message(store, "alice")
    conv_a2 = await store.create_conversation("alice")
    conv_b, msg_b = await _conversation_with_message(store, "bob")
    await store.set_feedback("alice", Feedback(message_id=msg_a.id, score=1))
    await store.set_feedback("alice", Feedback(message_id=msg_b.id, score=-1, comment="alice says"))
    await store.set_feedback("bob", Feedback(message_id=msg_b.id, kind="wrong_source"))
    await store.audit(AuditEvent(user_id="alice", action="chat", resource_ids=["x"]))
    await store.audit(AuditEvent(user_id="alice", action="chat"))
    await store.audit(AuditEvent(user_id="bob", action="chat"))

    # conv_a, conv_a2, msg_a, feedback on msg_a, alice's feedback on msg_b
    assert await store.delete_user_data("alice") == 5
    assert await store.list_conversations("alice") == []
    assert await store.get_conversation(conv_a.id) is None
    assert await store.get_conversation(conv_a2.id) is None
    assert await store.get_message(msg_a.id) is None
    assert await store.get_conversation(conv_b.id) is not None
    still = await store.get_message(msg_b.id)
    assert still and (still.feedback, still.feedback_comment) == (None, None)
    assert [e.kind for e in await store.list_feedback(msg_b.id)] == ["wrong_source"]  # type: ignore[attr-defined]

    # audit trail kept, user pseudonymized (same token for every event of the erased user)
    events = await store.list_audit_events()  # type: ignore[attr-defined]
    assert len(events) == 3
    assert not any(e.user_id == "alice" for e in events)
    erased = {e.user_id for e in events if e.user_id != "bob"}
    assert len(erased) == 1 and next(iter(erased)).startswith("erased:")
    assert await store.delete_user_data("alice") == 0


async def test_purge_conversations_uses_last_activity(store: MetadataStore):
    old, old_msg = await _conversation_with_message(store, "alice")
    revived = await store.create_conversation("alice")
    await asyncio.sleep(0.02)
    cutoff = datetime.now(UTC)
    await asyncio.sleep(0.02)
    await store.add_message(
        MessageRecord(conversation_id=revived.id, role="user", content="still active")
    )
    fresh = await store.create_conversation("bob")
    await store.set_feedback("alice", Feedback(message_id=old_msg.id, score=1))

    assert await store.purge_conversations(cutoff) == 1
    assert await store.get_conversation(old.id) is None
    assert await store.get_message(old_msg.id) is None
    assert await store.list_feedback(old_msg.id) == []  # type: ignore[attr-defined]
    assert await store.get_conversation(revived.id) is not None
    assert await store.get_conversation(fresh.id) is not None
    assert await store.purge_conversations(cutoff) == 0
    # naive datetimes are interpreted as UTC
    assert await store.purge_conversations(datetime.now() + timedelta(days=2)) == 2  # noqa: DTZ005


async def test_apply_retention():
    class Recorder(MemoryMetadataStore):
        cutoffs: list[datetime] = []

        async def purge_conversations(self, older_than: datetime) -> int:
            self.cutoffs.append(older_than)
            return 7

    store = Recorder()
    assert await apply_retention(store, 0) == 0
    assert await apply_retention(store, -3) == 0
    assert store.cutoffs == []
    before = datetime.now(UTC)
    assert await apply_retention(store, 30) == 7
    assert before - timedelta(days=30, seconds=1) < store.cutoffs[0] < before - timedelta(days=29)


# --------------------------------------------------------------------------- audit


async def test_audit_is_append_only_log(store: MetadataStore):
    e1 = AuditEvent(user_id="alice", action="chat", resource_ids=["d1", "d2"], details={"q": "hi"})
    e2 = AuditEvent(user_id="bob", action="document_view")
    await store.audit(e1)
    await store.audit(e2)
    events = await store.list_audit_events()  # type: ignore[attr-defined]
    assert [e.id for e in events] == [e2.id, e1.id]
    assert events[1].model_dump() == e1.model_dump()
    assert [e.id for e in await store.list_audit_events("alice")] == [e1.id]  # type: ignore[attr-defined]


async def test_isolation_of_returned_objects(store: MetadataStore):
    saved = await store.upsert_document(make_doc(metadata={"k": [1]}))
    saved.metadata["k"].append(2)
    saved.acl.append("hacked")
    got = await store.get_document(saved.id)
    assert got and got.metadata == {"k": [1]} and got.acl == ["group:hr"]


async def test_healthcheck(store: MetadataStore):
    assert await store.healthcheck()
