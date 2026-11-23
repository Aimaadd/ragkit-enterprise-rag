"""Postgres-specific behaviour (migrations, shared-table safety). Needs `docker compose up`."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator

import pytest

from ragkit.core.models import Chunk, DocumentRecord
from ragkit.storage.errors import StorageError
from ragkit.storage.metadata.postgres import PostgresMetadataStore, migration_files

pytestmark = pytest.mark.integration


@pytest.fixture
async def pg(pg_dsn: str) -> AsyncIterator[PostgresMetadataStore]:
    store = PostgresMetadataStore(dsn=pg_dsn, min_size=1, max_size=4)
    await store.startup()
    await store.migrate()
    yield store
    await store.aclose()


def doc(source_id: str = "a") -> DocumentRecord:
    return DocumentRecord(
        source_system="s",
        source_id=source_id,
        title="t",
        content_hash="h",
        raw_object_key="k",
        acl=["public"],
    )


def test_migrations_are_bundled_in_lexical_order():
    names = [n for n, _ in migration_files()]
    assert names[0] == "001_init.sql"
    assert names == sorted(names)


async def test_migrate_is_idempotent_and_tracked(pg: PostgresMetadataStore):
    await pg.migrate()
    async with pg.connection() as conn:
        cur = await conn.execute("SELECT version FROM schema_migrations ORDER BY version")
        applied = [r["version"] for r in await cur.fetchall()]
    assert applied == [n for n, _ in migration_files()]


async def test_concurrent_migrations_are_serialized(pg_dsn: str):
    other = f"{pg_dsn}"  # same database: the second run must find everything applied
    stores = [PostgresMetadataStore(dsn=other) for _ in range(3)]
    await asyncio.gather(*(s.migrate() for s in stores))


async def test_not_started_errors():
    store = PostgresMetadataStore(dsn="postgresql://nobody@127.0.0.1:1/none")
    with pytest.raises(StorageError):
        _ = store.pool


async def test_pool_exposed_for_reuse(pg: PostgresMetadataStore):
    async with pg.pool.connection() as conn:
        cur = await conn.execute("SHOW timezone")
        assert (await cur.fetchone())["TimeZone"] == "UTC"
    assert pg.dsn


async def test_chunks_table_is_extended_not_recreated(pg: PostgresMetadataStore):
    """Index implementations add tables/columns on `chunks`: replace_chunks must cope."""
    async with pg.connection() as conn:
        await conn.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector")
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS vec_test (chunk_id UUID PRIMARY KEY "
            "REFERENCES chunks(id) ON DELETE CASCADE, embedding REAL[])"
        )
    d = await pg.upsert_document(doc())
    chunks = [Chunk(document_id=d.id, chunk_index=i, content=f"c{i}") for i in range(3)]
    await pg.replace_chunks(d.id, chunks)
    async with pg.connection() as conn:
        await conn.execute(
            "INSERT INTO vec_test (chunk_id, embedding) SELECT id, '{1,2}' FROM chunks"
        )
        await conn.execute("UPDATE chunks SET tsv = to_tsvector('simple', content)")

    # replacing deletes old chunks by id (cascading to the vector table), keeps the extra column
    await pg.replace_chunks(d.id, chunks[:1])
    async with pg.connection() as conn:
        cur = await conn.execute("SELECT count(*) AS n FROM vec_test")
        assert (await cur.fetchone())["n"] == 0
    assert [c.id for c in await pg.get_document_chunks(d.id)] == [chunks[0].id]

    await pg.replace_chunks(d.id, chunks)
    await pg.delete_document(d.id)
    async with pg.connection() as conn:
        cur = await conn.execute("SELECT count(*) AS n FROM chunks")
        assert (await cur.fetchone())["n"] == 0


async def test_replace_chunks_is_transactional(pg: PostgresMetadataStore):
    d = await pg.upsert_document(doc())
    good = [Chunk(document_id=d.id, chunk_index=0, content="keep")]
    await pg.replace_chunks(d.id, good)
    dup = Chunk(document_id=d.id, chunk_index=1, content="x")
    with pytest.raises(Exception):  # noqa: B017 - duplicate primary key inside the batch
        await pg.replace_chunks(d.id, [dup, dup])
    assert [c.id for c in await pg.get_document_chunks(d.id)] == [good[0].id]


async def test_acl_sync_is_atomic_with_document(pg: PostgresMetadataStore):
    d = doc("atomic")
    await pg.upsert_document(d)
    clash = doc("atomic").model_copy(update={"acl": ["group:evil"]})  # same key, other id
    with pytest.raises(Exception):  # noqa: B017
        await pg.upsert_document(clash)
    async with pg.connection() as conn:
        cur = await conn.execute(
            "SELECT count(*) AS n FROM document_acl WHERE principal = 'group:evil'"
        )
        assert (await cur.fetchone())["n"] == 0
    assert (await pg.get_document(d.id)).acl == ["public"]


async def test_concurrent_upserts(pg: PostgresMetadataStore):
    docs = [doc(f"c{i}") for i in range(20)]
    await asyncio.gather(*(pg.upsert_document(d) for d in docs))
    await asyncio.gather(*(pg.upsert_document(d) for d in docs))
    found = {d.id for d in await pg.list_documents(limit=100)}
    assert {d.id for d in docs} <= found
    assert len({uuid.UUID(str(i)) for i in found}) == len(found)
