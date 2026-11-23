"""PostgreSQL helpers shared by the pgvector and pg_fts indexes."""

from __future__ import annotations

import os
from typing import Any
from uuid import UUID

from ragkit.core.errors import optional_import
from ragkit.core.models import ScoredChunk, SearchFilters

DEFAULT_DSN = "postgresql://rag:dev@localhost:5432/rag"

# Same selected columns for dense and lexical queries (plus a trailing ``score``).
SELECT_COLUMNS = """
  c.id AS chunk_id, c.document_id, c.content, c.section_path, c.page, c.kind, c.parent_id,
  c.metadata AS chunk_metadata, d.title, d.url, d.version, d.source_system
"""


def resolve_dsn(dsn: str | None) -> str:
    return dsn or os.environ.get("RAGKIT_PG_DSN") or DEFAULT_DSN


class PgPool:
    """Lazily opened psycopg async pool (opened by ``startup`` or at first use)."""

    def __init__(self, dsn: str | None, min_size: int = 1, max_size: int = 8):
        self.dsn = resolve_dsn(dsn)
        self.min_size = min_size
        self.max_size = max(max_size, min_size)
        self._pool: Any = None

    async def open(self) -> Any:
        if self._pool is None:
            pool_mod = optional_import("psycopg_pool", "postgres")
            optional_import("psycopg", "postgres")
            pool = pool_mod.AsyncConnectionPool(
                self.dsn, min_size=self.min_size, max_size=self.max_size, open=False
            )
            await pool.open(wait=True, timeout=15)
            self._pool = pool
        return self._pool

    def connection(self):
        """``async with pg.connection() as conn`` (opens the pool on first use)."""
        return _Lazy(self)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


class _Lazy:
    def __init__(self, pg: PgPool):
        self._pg = pg
        self._cm: Any = None

    async def __aenter__(self):
        pool = await self._pg.open()
        self._cm = pool.connection()
        return await self._cm.__aenter__()

    async def __aexit__(self, *exc: Any):
        return await self._cm.__aexit__(*exc)


def vector_literal(vector: Any) -> str:
    return "[" + ",".join(f"{float(x):.8g}" for x in vector) + "]"


def build_where(f: SearchFilters) -> tuple[str, dict[str, Any]]:
    """SQL predicate over aliases ``c`` (chunks), ``d`` (documents) for a SearchFilters.

    Caller must have checked that ``principals`` and ``statuses`` are non-empty.
    """
    from psycopg.types.json import Jsonb

    clauses = [
        "d.status = ANY(%(statuses)s)",
        "EXISTS (SELECT 1 FROM document_acl a WHERE a.document_id = d.id"
        " AND a.principal = ANY(%(principals)s))",
    ]
    params: dict[str, Any] = {
        "statuses": [s.value for s in f.statuses],
        "principals": list(f.principals),
    }
    if f.source_systems:
        clauses.append("d.source_system = ANY(%(source_systems)s)")
        params["source_systems"] = list(f.source_systems)
    if f.document_ids:
        clauses.append("d.id = ANY(%(document_ids)s)")
        params["document_ids"] = [UUID(str(i)) for i in f.document_ids]
    if f.languages:
        clauses.append("d.language = ANY(%(languages)s)")
        params["languages"] = list(f.languages)
    if f.kinds:
        clauses.append("c.kind = ANY(%(kinds)s)")
        params["kinds"] = list(f.kinds)
    if f.valid_at is not None:
        clauses.append(
            "(d.valid_from IS NULL OR d.valid_from <= %(valid_at)s)"
            " AND (d.valid_to IS NULL OR d.valid_to >= %(valid_at)s)"
        )
        params["valid_at"] = f.valid_at
    for i, (key, value) in enumerate(f.metadata.items()):
        params[f"m{i}"] = Jsonb({key: value})
        params[f"ml{i}"] = Jsonb({key: [value]})  # scalar also matches a list element
        clauses.append(
            f"(d.metadata @> %(m{i})s OR d.metadata @> %(ml{i})s"
            f" OR c.metadata @> %(m{i})s OR c.metadata @> %(ml{i})s)"
        )
    return " AND ".join(f"({c})" for c in clauses), params


def row_to_scored(row: dict[str, Any], score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        score=float(score),
        content=row["content"],
        section_path=row["section_path"],
        page=row["page"],
        kind=row["kind"],
        parent_id=row["parent_id"],
        title=row["title"],
        url=row["url"],
        version=row["version"],
        source_system=row["source_system"],
        metadata=row["chunk_metadata"] or {},
    )
