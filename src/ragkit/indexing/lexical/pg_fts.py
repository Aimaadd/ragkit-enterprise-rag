from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from ragkit.core.errors import ConfigError
from ragkit.core.interfaces import LexicalIndex
from ragkit.core.models import DocumentStatus, IndexedChunk, ScoredChunk, SearchFilters
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.indexing._pg import SELECT_COLUMNS, PgPool, build_where, row_to_scored
from ragkit.indexing.text import STOPWORDS_EN, STOPWORDS_FR, SynonymMap, code_like_tokens, fold

log = get_logger(__name__)

_LOCK_KEY = 7_283_002
_IDENT = re.compile(r"[a-z_][a-z0-9_]*")
_STOP = STOPWORDS_FR | STOPWORDS_EN


def strip_stopwords(query: str) -> str:
    """Drop bare stopwords (PostgreSQL's French list misses ``les``, ``le``...).

    Quoted phrases, ``-negations`` and the ``or`` operator are left untouched.
    """
    out = []
    for part in re.split(r'("[^"]*"?)', query):
        if part.startswith('"'):
            out.append(part)
            continue
        kept = [
            w
            for w in part.split()
            if w.lower() == "or" or w.startswith("-") or fold(w).strip("'.,;:!?()[]{}") not in _STOP
        ]
        out.append(" ".join(kept))
    return " ".join(p for p in out if p).strip()


@register("lexical_index", "pg_fts")
class PgFtsIndex(LexicalIndex):
    """PostgreSQL full-text search on ``chunks.content`` (generated ``content_tsv`` + GIN).

    * ``text_search_config`` (default ``french``). With ``unaccent`` (default) and the
      extension available, a derived config ``<config>_unaccent`` (unaccent + stemmer) is
      created so that ``electricite`` matches ``électricité``; otherwise the plain config is used.
    * Query: ``websearch_to_tsquery`` (AND); if it returns fewer than ``k`` rows the terms are
      OR-ed; if still short and the query contains code-like tokens (``PRC-042``) a ``pg_trgm``
      word-similarity fallback appends more rows. Scores: ``ts_rank_cd`` (fallback: similarity).
    * ``synonyms`` (dict/list/YAML path) are applied as extra query variants.
    * ``upsert`` and ``update_document_access`` are no-ops: the metadata store writes the chunk
      rows and ``content_tsv`` is a generated column; ACL/status are joined at query time.
    """

    def __init__(
        self,
        dsn: str | None = None,
        text_search_config: str = "french",
        unaccent: bool = True,
        trigram_fallback: bool = True,
        synonyms: Any = None,
        min_pool_size: int = 1,
        max_pool_size: int = 8,
        trigram_threshold: float = 0.5,
    ):
        if not _IDENT.fullmatch(text_search_config):
            raise ConfigError(f"invalid text_search_config {text_search_config!r}")
        self.pg = PgPool(dsn, min_pool_size, max_pool_size)
        self.base_config = text_search_config
        self.config = text_search_config
        self.use_unaccent = unaccent
        self.trigram_fallback = trigram_fallback
        self.trigram_threshold = trigram_threshold
        self.synonyms = SynonymMap.load(synonyms)
        self.ready = False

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

    # -- schema

    async def _setup_unaccent(self, conn) -> bool:
        derived = f"{self.base_config}_unaccent"
        try:
            async with conn.transaction():  # savepoint: extension may need superuser
                await conn.execute("CREATE EXTENSION IF NOT EXISTS unaccent")
                cur = await conn.execute(
                    "SELECT 1 FROM pg_ts_config WHERE cfgname = %s", (derived,)
                )
                if await cur.fetchone() is None:
                    await conn.execute(
                        f"CREATE TEXT SEARCH CONFIGURATION {derived} (COPY = {self.base_config})"
                    )
                    await conn.execute(
                        f"ALTER TEXT SEARCH CONFIGURATION {derived} ALTER MAPPING FOR"
                        f" hword, hword_part, word WITH unaccent, {self.base_config}_stem"
                    )
        except Exception as exc:
            log.warning("unaccent unavailable (%s); using plain '%s'", exc, self.base_config)
            return False
        return True

    async def ensure_schema(self) -> None:
        async with self.pg.connection() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK_KEY,))
            self.config = self.base_config
            if self.use_unaccent and await self._setup_unaccent(conn):
                self.config = f"{self.base_config}_unaccent"
            cur = await conn.execute(
                "SELECT pg_get_expr(ad.adbin, ad.adrelid) FROM pg_attribute at"
                " LEFT JOIN pg_attrdef ad ON ad.adrelid = at.attrelid AND ad.adnum = at.attnum"
                " WHERE at.attrelid = 'chunks'::regclass AND at.attname = 'content_tsv'"
                " AND NOT at.attisdropped"
            )
            row = await cur.fetchone()
            if row is not None and f"'{self.config}'" not in (row[0] or ""):
                log.warning("content_tsv uses another config; rebuilding it with '%s'", self.config)
                await conn.execute("ALTER TABLE chunks DROP COLUMN content_tsv")
                row = None
            if row is None:
                await conn.execute(
                    "ALTER TABLE chunks ADD COLUMN content_tsv tsvector GENERATED ALWAYS AS"
                    f" (to_tsvector('{self.config}', coalesce(content, ''))) STORED"
                )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_content_tsv_idx ON chunks USING gin (content_tsv)"
            )
            if self.trigram_fallback:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
                await conn.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_content_trgm_idx"
                    " ON chunks USING gin (content gin_trgm_ops)"
                )
        self.ready = True

    # -- writes (handled by the metadata store / generated column)

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        return None

    async def delete_document(self, document_id: UUID) -> None:
        return None  # rows are deleted with the chunks by the metadata store

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        return None

    # -- search

    def _query_sql(self, params: dict[str, Any], query: str) -> str:
        variants = [query, *self.synonyms.variants(query)] if self.synonyms else [query]
        parts = []
        for i, v in enumerate(variants):
            params[f"q{i}"] = v
            parts.append(f"websearch_to_tsquery('{self.config}', %(q{i})s)")
        return " || ".join(parts)

    async def search(self, query: str, filters: SearchFilters, k: int) -> list[ScoredChunk]:
        if not self.ready:
            await self.ensure_schema()
        query = strip_stopwords(query)
        if not query.strip() or not filters.principals or not filters.statuses or k <= 0:
            return []
        where, base_params = build_where(filters)
        params = {**base_params, "k": k}
        tsq = self._query_sql(params, query)

        async def fts(or_semantics: bool) -> list[ScoredChunk]:
            expr = f"replace(({tsq})::text, ' & ', ' | ')::tsquery" if or_semantics else f"({tsq})"
            sql = (
                f"SELECT {SELECT_COLUMNS}, ts_rank_cd(c.content_tsv, q.query, 1) AS score"
                f" FROM chunks c JOIN documents d ON d.id = c.document_id,"
                f" LATERAL (SELECT {expr} AS query) q"
                f" WHERE c.content_tsv @@ q.query AND {where}"
                f" ORDER BY score DESC, c.id LIMIT %(k)s"
            )
            return await self._fetch(sql, params)

        results = await fts(False)
        if len(results) < k:
            results = await fts(True)  # superset of the AND matches
        if len(results) < k and self.trigram_fallback:
            seen = {r.chunk_id for r in results}
            for r in await self._trigram(query, where, base_params, k):
                if r.chunk_id not in seen and len(results) < k:
                    results.append(r)
        return results

    async def _trigram(
        self, query: str, where: str, base_params: dict[str, Any], k: int
    ) -> list[ScoredChunk]:
        tokens = code_like_tokens(query)
        if not tokens:
            return []
        params = {**base_params, "k": k, "thr": self.trigram_threshold}
        scores = []
        conds = []
        for i, tok in enumerate(tokens):
            params[f"t{i}"] = tok.lower()
            conds.append(f"%(t{i})s <%% c.content")
            scores.append(f"word_similarity(%(t{i})s, c.content)")
        sql = (
            f"SELECT {SELECT_COLUMNS}, GREATEST({', '.join(scores)}) AS score"
            f" FROM chunks c JOIN documents d ON d.id = c.document_id"
            f" WHERE ({' OR '.join(conds)}) AND {where} ORDER BY score DESC, c.id LIMIT %(k)s"
        )
        return await self._fetch(sql, params, trigram=True)

    async def _fetch(
        self, sql: str, params: dict[str, Any], trigram: bool = False
    ) -> list[ScoredChunk]:
        from psycopg.rows import dict_row

        async with self.pg.connection() as conn, conn.transaction():
            if trigram:
                await conn.execute(
                    f"SET LOCAL pg_trgm.word_similarity_threshold = {float(params['thr'])}"
                )
            cur = conn.cursor(row_factory=dict_row)
            await cur.execute(sql, params)
            rows = await cur.fetchall()
        return [row_to_scored(r, r["score"]) for r in rows]
