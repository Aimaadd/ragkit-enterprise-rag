from __future__ import annotations

import re
from collections.abc import Sequence
from uuid import UUID

from ragkit.core.interfaces import VectorIndex
from ragkit.core.models import DocumentStatus, IndexedChunk, ScoredChunk, SearchFilters
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.indexing._common import slug
from ragkit.indexing._pg import (
    SELECT_COLUMNS,
    PgPool,
    build_where,
    row_to_scored,
    vector_literal,
)

log = get_logger(__name__)

HNSW_MAX_DIMS = 2000  # above this, the index is built on a halfvec expression (pgvector >= 0.7)
_LOCK_KEY = 7_283_001


def table_name(model_name: str, dimension: int) -> str:
    """``chunk_embeddings_<slug>_<dim>`` (always <= 63 chars, the identifier limit)."""
    prefix, suffix = "chunk_embeddings_", f"_{dimension}"
    return f"{prefix}{slug(model_name, 63 - len(prefix) - len(suffix))}{suffix}"


@register("vector_index", "pgvector")
class PgVectorIndex(VectorIndex):
    """pgvector (HNSW, cosine) with one embeddings table per model and dimension.

    Chunk and document rows (content, ACL, status...) live in the base schema and are written by
    the metadata store *before* ``upsert``, which only writes ``(chunk_id, embedding)``.
    Filtering (status, ACL, scope, validity, metadata) happens in SQL, in the same query as the
    ANN scan; with pgvector >= 0.8 ``hnsw.iterative_scan`` keeps recall under selective filters.
    Switching embedding model creates a new table next to the old one (blue/green).
    ``update_document_access`` is a no-op: ACL/status are read from ``document_acl`` and
    ``documents`` at query time. Vectors for > 2000 dims use a ``halfvec`` HNSW index.
    """

    def __init__(
        self,
        dsn: str | None = None,
        ef_search: int = 100,
        m: int = 16,
        ef_construction: int = 128,
        iterative_scan: str | None = "relaxed_order",
        min_pool_size: int = 1,
        max_pool_size: int = 8,
        max_scan_tuples: int | None = None,
    ):
        if iterative_scan not in (None, "off", "strict_order", "relaxed_order"):
            raise ValueError(f"invalid iterative_scan {iterative_scan!r}")
        self.pg = PgPool(dsn, min_pool_size, max_pool_size)
        self.ef_search = int(ef_search)
        self.m = int(m)
        self.ef_construction = int(ef_construction)
        self.iterative_scan = iterative_scan
        self.max_scan_tuples = max_scan_tuples
        self.table: str | None = None
        self.dimension: int | None = None

    async def startup(self) -> None:
        await self.pg.open()

    async def aclose(self) -> None:
        await self.pg.close()

    async def healthcheck(self) -> bool:
        try:
            async with self.pg.connection() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    @property
    def _halfvec(self) -> bool:
        return bool(self.dimension and self.dimension > HNSW_MAX_DIMS)

    def _distance_expr(self, column: str, param: str) -> str:
        if self._halfvec:
            d = self.dimension
            return f"{column}::halfvec({d}) <=> {param}::halfvec({d})"
        return f"{column} <=> {param}::vector"

    async def ensure_schema(self, dimension: int, model_name: str) -> None:
        table = table_name(model_name, dimension)
        if not re.fullmatch(r"[a-z0-9_]+", table):  # defensive: used in DDL
            raise ValueError(f"unsafe table name {table!r}")
        self.table, self.dimension = table, dimension
        async with self.pg.connection() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(
                f"CREATE TABLE IF NOT EXISTS {table} ("
                f" chunk_id UUID PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,"
                f" embedding vector({dimension}) NOT NULL)"
            )
            target = (
                f"(embedding::halfvec({dimension})) halfvec_cosine_ops"
                if self._halfvec
                else ("embedding vector_cosine_ops")
            )
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw ({target})"
                f" WITH (m = {self.m}, ef_construction = {self.ef_construction})"
            )
        log.info("pgvector table %s ready (dim=%d, model=%s)", table, dimension, model_name)

    def _require_table(self) -> str:
        if self.table is None:
            raise RuntimeError("ensure_schema() must be called before using the pgvector index")
        return self.table

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        table = self._require_table()
        rows = []
        for c in chunks:
            if c.embedding is None:
                raise ValueError(f"chunk {c.id} has no embedding")
            if len(c.embedding) != self.dimension:
                raise ValueError(
                    f"embedding has {len(c.embedding)} dims, table {table} expects {self.dimension}"
                )
            rows.append((c.id, vector_literal(c.embedding)))
        if not rows:
            return
        async with self.pg.connection() as conn, conn.cursor() as cur:
            await cur.executemany(
                f"INSERT INTO {table} (chunk_id, embedding) VALUES (%s, %s::vector)"
                f" ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding",
                rows,
            )

    async def delete_document(self, document_id: UUID) -> None:
        """Delete the embeddings of the document's chunks (also cascaded by the FK)."""
        table = self._require_table()
        async with self.pg.connection() as conn:
            await conn.execute(
                f"DELETE FROM {table} WHERE chunk_id IN"
                f" (SELECT id FROM chunks WHERE document_id = %s)",
                (document_id,),
            )

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        return None  # ACL and status are joined from document_acl / documents at query time

    async def search(
        self, embedding: Sequence[float], filters: SearchFilters, k: int
    ) -> list[ScoredChunk]:
        from psycopg.rows import dict_row

        table = self._require_table()
        if not filters.principals or not filters.statuses or k <= 0:
            return []
        if len(embedding) != self.dimension:
            raise ValueError(f"query has {len(embedding)} dims, table expects {self.dimension}")
        where, params = build_where(filters)
        params.update(q=vector_literal(embedding), k=k)
        dist = self._distance_expr("e.embedding", "%(q)s")
        sql = (
            f"SELECT {SELECT_COLUMNS}, 1 - ({dist}) AS score"
            f" FROM {table} e JOIN chunks c ON c.id = e.chunk_id"
            f" JOIN documents d ON d.id = c.document_id"
            f" WHERE {where} ORDER BY {dist} LIMIT %(k)s"
        )
        async with self.pg.connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL hnsw.ef_search = {self.ef_search}")
                await self._enable_iterative_scan(conn)
                cur = conn.cursor(row_factory=dict_row)
                await cur.execute(sql, params)
                rows = await cur.fetchall()
        out = [row_to_scored(r, r["score"]) for r in rows]
        out.sort(key=lambda s: -s.score)  # relaxed_order may return slightly unordered rows
        return out

    async def _enable_iterative_scan(self, conn) -> None:
        if not self.iterative_scan:
            return
        try:
            async with conn.transaction():  # savepoint: unknown GUC on pgvector < 0.8
                await conn.execute(f"SET LOCAL hnsw.iterative_scan = {self.iterative_scan}")
                if self.max_scan_tuples:
                    await conn.execute(
                        f"SET LOCAL hnsw.max_scan_tuples = {int(self.max_scan_tuples)}"
                    )
        except Exception:
            log.debug("hnsw.iterative_scan unavailable (pgvector < 0.8), continuing without")
