"""Memory metadata store: JSON persistence and multi-process sharing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from ragkit.core.config import ComponentConfig
from ragkit.core.models import Chunk, DocumentRecord, DocumentStatus, MessageRecord
from ragkit.core.registry import create, resolve
from ragkit.storage.errors import StorageError
from ragkit.storage.metadata.memory import MemoryMetadataStore


def doc(source_id: str = "a", **kw) -> DocumentRecord:
    return DocumentRecord(
        connector="fs",
        source_system="filesystem",
        source_id=source_id,
        title=source_id,
        content_hash="h",
        raw_object_key=f"raw/{source_id}",
        acl=["public"],
        **kw,
    )


async def open_store(path: Path, **kw) -> MemoryMetadataStore:
    store = MemoryMetadataStore(persist_path=path, **kw)
    await store.startup()
    return store


def test_registered_and_built_from_options(tmp_path: Path):
    assert resolve("metadata_store", "memory") is MemoryMetadataStore
    store = create(
        "metadata_store",
        ComponentConfig(type="memory", options={"persist_path": str(tmp_path / "m.json")}),
    )
    assert isinstance(store, MemoryMetadataStore)


async def test_state_survives_restart(tmp_path: Path):
    path = tmp_path / "sub" / "meta.json"
    s1 = await open_store(path)
    d = await s1.upsert_document(doc())
    chunk = Chunk(document_id=d.id, chunk_index=0, content="hello")
    await s1.replace_chunks(d.id, [chunk])
    await s1.set_cursor("fs", "cur")
    conv = await s1.create_conversation("alice", "t")
    msg = await s1.add_message(MessageRecord(conversation_id=conv.id, role="user", content="q"))
    await s1.aclose()  # flushes the debounced write

    s2 = await open_store(path)
    assert (await s2.get_document(d.id)).model_dump() == d.model_dump()
    assert [c.id for c in await s2.get_document_chunks(d.id)] == [chunk.id]
    assert await s2.get_cursor("fs") == "cur"
    assert [m.id for m in await s2.get_messages(conv.id)] == [msg.id]
    await s2.aclose()
    assert not list(path.parent.glob("*.tmp"))


async def test_debounced_write_happens_without_close(tmp_path: Path):
    path = tmp_path / "meta.json"
    s = await open_store(path, debounce_ms=20)
    await s.upsert_document(doc())
    await s.set_cursor("fs", "1")
    assert not path.exists()  # debounced
    await asyncio.sleep(0.2)
    data = json.loads(path.read_text())
    assert len(data["tables"]["documents"]) == 1
    await s.aclose()


async def test_aclose_without_changes_writes_nothing(tmp_path: Path):
    path = tmp_path / "meta.json"
    s = await open_store(path)
    await s.aclose()
    assert not path.exists()


async def test_reader_process_sees_other_process_writes(tmp_path: Path):
    """`ragkit serve` (reader) must see what `ragkit ingest` (writer) persisted afterwards."""
    path = tmp_path / "meta.json"
    server = await open_store(path, debounce_ms=0)
    ingest = await open_store(path, debounce_ms=0)
    d = await ingest.upsert_document(doc())
    await ingest.replace_chunks(d.id, [Chunk(document_id=d.id, chunk_index=0, content="x")])
    assert (await server.get_document(d.id)) is not None
    assert len(await server.get_document_chunks(d.id)) == 1
    await ingest.delete_document(d.id)
    assert await server.get_document(d.id) is None
    assert await server.get_document_chunks(d.id) == []


async def test_concurrent_writers_do_not_lose_updates(tmp_path: Path):
    """Server writes a conversation while ingest wrote documents the server never loaded."""
    path = tmp_path / "meta.json"
    server = await open_store(path, debounce_ms=0)
    ingest = await open_store(path, debounce_ms=0)
    d1 = await ingest.upsert_document(doc("a"))
    conv = await server.create_conversation("alice")  # server hasn't reloaded in between
    d2 = await ingest.upsert_document(doc("b"))
    await server.add_message(MessageRecord(conversation_id=conv.id, role="user", content="q"))
    await ingest.aclose()
    await server.aclose()

    final = await open_store(path)
    assert {d.id for d in await final.list_documents()} == {d1.id, d2.id}
    assert await final.get_conversation(conv.id) is not None
    assert len(await final.get_messages(conv.id)) == 1


async def test_merge_keeps_deletes_and_cascades(tmp_path: Path):
    path = tmp_path / "meta.json"
    a = await open_store(path, debounce_ms=0)
    d = await a.upsert_document(doc())
    await a.replace_chunks(d.id, [Chunk(document_id=d.id, chunk_index=0, content="x")])
    b = await open_store(path, debounce_ms=0)
    await b.set_document_status(d.id, DocumentStatus.OBSOLETE)
    await a.set_cursor("fs", "z")  # a is stale: must merge, not overwrite
    got = await open_store(path)
    doc_after = await got.get_document(d.id)
    assert doc_after is not None and doc_after.status is DocumentStatus.OBSOLETE
    assert await got.get_cursor("fs") == "z"


async def test_corrupted_snapshot_is_reported(tmp_path: Path):
    path = tmp_path / "meta.json"
    path.write_text("{not json")
    s = MemoryMetadataStore(persist_path=path)
    with pytest.raises(StorageError):
        await s.startup()


async def test_volatile_store_needs_no_path():
    s = MemoryMetadataStore()
    await s.startup()
    d = await s.upsert_document(doc())
    await s.aclose()
    assert (await s.get_document(d.id)) is not None
