"""Shared fixtures for the indexing tests: datasets and per-backend harnesses."""

from __future__ import annotations

import importlib.util
import os
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from ragkit.core.models import DocumentStatus, IndexedChunk
from ragkit.indexing.embedders.hash import HashEmbedder

PG_DSN = os.environ.get("RAGKIT_PG_DSN", "postgresql://rag:dev@localhost:5432/rag")
OPENSEARCH_URL = os.environ.get("RAGKIT_OPENSEARCH_URL", "http://localhost:9200")
QDRANT_URL = os.environ.get("RAGKIT_QDRANT_URL", "http://localhost:6333")
INIT_SQL = Path(__file__).parents[2] / "src/ragkit/storage/sql/001_init.sql"
DIM = 64
MODEL = "hash-contract"

SYNONYMS = {"rh": ["ressources humaines"]}


def make_chunk(
    text: str,
    *,
    doc: UUID | None = None,
    index: int = 0,
    acl: list[str] | None = None,
    status: DocumentStatus = DocumentStatus.ACTIVE,
    source_system: str = "sharepoint",
    language: str | None = "fr",
    kind: str = "chunk",
    title: str = "Titre",
    url: str | None = "https://example.test/doc",
    version: str | None = "1",
    valid_from: date | None = None,
    valid_to: date | None = None,
    doc_metadata: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    section_path: str | None = "A > B",
    page: int | None = 3,
    parent_id: UUID | None = None,
) -> IndexedChunk:
    return IndexedChunk(
        id=uuid.uuid4(),
        document_id=doc or uuid.uuid4(),
        chunk_index=index,
        content=text,
        section_path=section_path,
        page=page,
        kind=kind,  # type: ignore[arg-type]
        parent_id=parent_id,
        metadata=metadata or {},
        acl=acl if acl is not None else ["public"],
        status=status,
        source_system=source_system,
        language=language,
        title=title,
        url=url,
        version=version,
        valid_from=valid_from,
        valid_to=valid_to,
        doc_metadata=doc_metadata or {},
    )


async def embed(chunks: list[IndexedChunk]) -> list[IndexedChunk]:
    emb = HashEmbedder(dimension=DIM, model_name=MODEL)
    vectors = await emb.embed_documents([c.content for c in chunks])
    return [
        c.model_copy(update={"embedding": v, "embedding_model": MODEL})
        for c, v in zip(chunks, vectors, strict=True)
    ]


@dataclass
class Dataset:
    """Chunks covering every filter dimension; ids are fresh per test."""

    chunks: dict[str, IndexedChunk] = field(default_factory=dict)

    def __getitem__(self, key: str) -> IndexedChunk:
        return self.chunks[key]

    def all(self) -> list[IndexedChunk]:
        return list(self.chunks.values())

    def ids(self, *keys: str) -> set[UUID]:
        return {self.chunks[k].id for k in keys}


def build_dataset() -> Dataset:
    d_hr, d_fin, d_old, d_exp, d_en, d_fut = (uuid.uuid4() for _ in range(6))
    parent = uuid.uuid4()
    hr_md = {
        "department": "RH",
        "tags": ["people", "policy"],
        "level": 2,
        "draft": False,
        "owner": {"team": "paie", "site": "paris"},
    }  # document metadata: same on all its chunks
    c = {
        "conges": make_chunk(
            "Les congés payés sont de vingt-cinq jours ouvrés par an pour tous les salariés.",
            doc=d_hr,
            title="Politique de congés",
            version="3",
            section_path="RH > Congés",
            page=2,
            valid_from=date(2024, 1, 1),
            doc_metadata=hr_md,
            metadata={"confidential": False},
        ),
        "iso": make_chunk(
            "La procédure PRC-042 décrit la conformité à la norme ISO-27001 pour la sécurité.",
            doc=d_hr,
            index=1,
            doc_metadata=hr_md,
            valid_from=date(2024, 1, 1),
            title="Politique de congés",
            version="3",
            metadata={"confidential": True, "tags": ["iso"]},
        ),
        "question": make_chunk(
            "Combien de jours de congés payés par an ?",
            doc=d_hr,
            index=2,
            kind="question",
            parent_id=parent,
            valid_from=date(2024, 1, 1),
            title="Politique de congés",
            version="3",
            doc_metadata=hr_md,
        ),
        "finance": make_chunk(
            "Le budget prévisionnel est validé par le comité finance chaque trimestre.",
            doc=d_fin,
            acl=["group:finance"],
            source_system="confluence",
            title="Budget",
            doc_metadata={"department": "Finance", "level": 3},
        ),
        "obsolete": make_chunk(
            "Ancienne politique: les congés payés étaient de vingt-quatre jours.",
            doc=d_old,
            status=DocumentStatus.OBSOLETE,
            title="Ancienne politique",
            version="2",
        ),
        "draft": make_chunk(
            "Brouillon: nouvelle règle de télétravail à valider.",
            doc=uuid.uuid4(),
            status=DocumentStatus.DRAFT,
            title="Brouillon",
        ),
        "expired": make_chunk(
            "Prime exceptionnelle de fin d'année valable jusqu'en 2023 pour les salariés.",
            doc=d_exp,
            title="Prime",
            valid_from=date(2022, 1, 1),
            valid_to=date(2023, 12, 31),
        ),
        "english": make_chunk(
            "The onboarding checklist explains how new employees receive their laptop.",
            doc=d_en,
            language="en",
            source_system="confluence",
            title="Onboarding",
            acl=["public", "group:it"],
        ),
        "future": make_chunk(
            "Le futur règlement intérieur entrera en application l'an prochain.",
            doc=d_fut,
            title="Règlement",
            valid_from=date(2030, 1, 1),
        ),
        "synonym": make_chunk(
            "Le service des ressources humaines gère les contrats de travail.",
            doc=uuid.uuid4(),
            title="Organisation",
        ),
        "stem": make_chunk(
            "Électricité: les documents d'installation doivent être archivés.",
            doc=uuid.uuid4(),
            title="Installations",
        ),
    }
    return Dataset(chunks=c)


@pytest.fixture
def dataset() -> Dataset:
    return build_dataset()


# --------------------------------------------------------------------------- postgres harness


@pytest.fixture(scope="session")
def pg_schema():
    """Throw-away database with the base schema (001_init.sql), as the metadata store would
    create it. Isolated so rows ingested in the shared database never leak into assertions."""
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    name = f"ragkit_indexing_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    dsn = make_conninfo(**{**conninfo_to_dict(PG_DSN), "dbname": name})
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(INIT_SQL.read_text())
    yield dsn
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


class PgHarness:
    """Writes documents/ACL/chunk rows like the metadata store, and cleans up after the test."""

    def __init__(self, dsn: str):
        self.dsn = dsn
        self.doc_ids: set[UUID] = set()
        self.tables: list[str] = []  # scratch tables dropped at cleanup

    async def _exec(self, sql: str, *args: Any) -> None:
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            await conn.execute(sql, args)  # type: ignore[arg-type]

    async def write(self, chunks: list[IndexedChunk]) -> None:
        import psycopg
        from psycopg.types.json import Jsonb

        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            for doc_id in {c.document_id for c in chunks}:
                c = next(x for x in chunks if x.document_id == doc_id)
                self.doc_ids.add(doc_id)
                await conn.execute(
                    "INSERT INTO documents (id, source_system, source_id, title, url, version, status,"
                    " valid_from, valid_to, language, content_hash, raw_object_key, metadata)"
                    " VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'h','k',%s)"
                    " ON CONFLICT (id) DO UPDATE SET status = EXCLUDED.status, title = EXCLUDED.title",
                    (
                        doc_id,
                        c.source_system,
                        str(doc_id),
                        c.title,
                        c.url,
                        c.version,
                        c.status.value,
                        c.valid_from,
                        c.valid_to,
                        c.language,
                        Jsonb(c.doc_metadata),
                    ),
                )
                for principal in c.acl:
                    await conn.execute(
                        "INSERT INTO document_acl VALUES (%s,%s) ON CONFLICT DO NOTHING",
                        (doc_id, principal),
                    )
            for c in chunks:
                await conn.execute(
                    "INSERT INTO chunks (id, document_id, chunk_index, kind, parent_id, section_path,"
                    " page, content, metadata) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)"
                    " ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content",
                    (
                        c.id,
                        c.document_id,
                        c.chunk_index,
                        c.kind,
                        c.parent_id,
                        c.section_path,
                        c.page,
                        c.content,
                        Jsonb(c.metadata),
                    ),
                )
            await conn.commit()

    async def set_access(self, document_id: UUID, acl: list[str], status: DocumentStatus) -> None:
        await self._exec("DELETE FROM document_acl WHERE document_id = %s", document_id)
        for p in acl:
            await self._exec("INSERT INTO document_acl VALUES (%s,%s)", document_id, p)
        await self._exec(
            "UPDATE documents SET status = %s WHERE id = %s", status.value, document_id
        )

    async def delete_rows(self, document_id: UUID) -> None:
        await self._exec("DELETE FROM documents WHERE id = %s", document_id)

    async def cleanup(self) -> None:
        for doc_id in self.doc_ids:
            await self._exec("DELETE FROM documents WHERE id = %s", doc_id)
        for table in self.tables:
            await self._exec(f"DROP TABLE IF EXISTS {table}")


@pytest.fixture
async def pg_db(pg_schema):
    """Harness for tests that use postgres directly; cleans the rows it wrote."""
    harness = PgHarness(pg_schema)
    yield harness
    await harness.cleanup()


@pytest.fixture
def pg_harness(pg_schema):
    """Sync fixture (usable through getfixturevalue); the backend fixtures await cleanup()."""
    return PgHarness(pg_schema)


# --------------------------------------------------------------------------- backend wrappers


@pytest.fixture
def chunk_factory():
    return make_chunk


@pytest.fixture
def embed_chunks():
    return embed


@pytest.fixture
def hash_embedder() -> HashEmbedder:
    return HashEmbedder(dimension=DIM, model_name=MODEL)


class Backend:
    """Uniform driver over an index: ingest / set_access / remove / search."""

    def __init__(self, index: Any, kind: str, pg: PgHarness | None = None):
        self.index, self.kind, self.pg = index, kind, pg
        self.embedder = HashEmbedder(dimension=DIM, model_name=MODEL)

    async def ingest(self, chunks: list[IndexedChunk]) -> None:
        if self.kind == "vector":
            chunks = await embed(chunks)
        if self.pg:
            await self.pg.write(chunks)
        await self.index.upsert(chunks)

    async def set_access(self, document_id: UUID, acl: list[str], status: DocumentStatus) -> None:
        if self.pg:
            await self.pg.set_access(document_id, acl, status)
        await self.index.update_document_access(document_id, acl, status)

    async def remove(self, document_id: UUID) -> None:
        await self.index.delete_document(document_id)
        if self.pg:
            await self.pg.delete_rows(document_id)

    async def search(self, query: str, filters: Any, k: int = 10):
        if self.kind == "vector":
            return await self.index.search(await self.embedder.embed_query(query), filters, k)
        return await self.index.search(query, filters, k)


def _vector_params():
    integ = pytest.mark.integration
    has_qdrant = importlib.util.find_spec("qdrant_client") is not None
    return [
        "memory",
        pytest.param(
            "qdrant_local",
            marks=pytest.mark.skipif(not has_qdrant, reason="qdrant-client not installed"),
        ),
        pytest.param("pgvector", marks=integ),
        pytest.param("qdrant", marks=integ),
        pytest.param("opensearch", marks=integ),
    ]


def _lexical_params():
    integ = pytest.mark.integration
    return ["memory", pytest.param("pg_fts", marks=integ), pytest.param("opensearch", marks=integ)]


@pytest.fixture(params=_vector_params())
async def vector_backend(request, tmp_path):
    name = request.param
    suffix = uuid.uuid4().hex[:10]
    pg = None
    cleanup = None
    if name == "memory":
        from ragkit.indexing.vector.memory import MemoryVectorIndex

        index = MemoryVectorIndex()
    elif name == "pgvector":
        dsn = request.getfixturevalue("pg_schema")
        pg = request.getfixturevalue("pg_harness")
        from ragkit.indexing.vector.pgvector import PgVectorIndex

        index = PgVectorIndex(dsn=dsn, ef_search=100)
    elif name in ("qdrant", "qdrant_local"):
        from ragkit.indexing.vector.qdrant import QdrantIndex

        index = (
            QdrantIndex(location=":memory:")
            if name == "qdrant_local"
            else QdrantIndex(url=QDRANT_URL, collection=f"ragkit_test_{suffix}")
        )
        if name == "qdrant":

            async def cleanup():
                await index.client.delete_collection(index.collection)
    else:
        from ragkit.indexing.vector.opensearch import OpenSearchVectorIndex

        index = OpenSearchVectorIndex(
            url=OPENSEARCH_URL, index_name=f"ragkit_test_v_{suffix}", refresh=True
        )

        async def cleanup():
            await index.conn.call(
                index.conn.client.indices.delete, index=index.index, ignore_unavailable=True
            )

    await index.startup()
    await index.ensure_schema(DIM, MODEL)
    yield Backend(index, "vector", pg)
    if cleanup:
        await cleanup()
    if pg:
        await pg.cleanup()
    await index.aclose()


@pytest.fixture(params=_lexical_params())
async def lexical_backend(request):
    name = request.param
    suffix = uuid.uuid4().hex[:10]
    pg = None
    cleanup = None
    if name == "memory":
        from ragkit.indexing.lexical.memory import MemoryLexicalIndex

        index = MemoryLexicalIndex(synonyms=SYNONYMS)
    elif name == "pg_fts":
        dsn = request.getfixturevalue("pg_schema")
        pg = request.getfixturevalue("pg_harness")
        from ragkit.indexing.lexical.pg_fts import PgFtsIndex

        index = PgFtsIndex(dsn=dsn, synonyms=SYNONYMS)
    else:
        from ragkit.indexing.lexical.opensearch import OpenSearchLexicalIndex

        index = OpenSearchLexicalIndex(
            url=OPENSEARCH_URL,
            index_name=f"ragkit_test_l_{suffix}",
            synonyms=SYNONYMS,
            refresh=True,
        )

        async def cleanup():
            await index.conn.call(
                index.conn.client.indices.delete, index=index.index, ignore_unavailable=True
            )

    await index.startup()
    await index.ensure_schema()
    yield Backend(index, "lexical", pg)
    if cleanup:
        await cleanup()
    if pg:
        await pg.cleanup()
    await index.aclose()
