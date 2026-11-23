from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from ragkit.core.errors import ConfigError
from ragkit.core.interfaces import VectorIndex
from ragkit.core.models import DocumentStatus, IndexedChunk, ScoredChunk, SearchFilters
from ragkit.core.registry import register
from ragkit.indexing import _opensearch as os_
from ragkit.indexing._common import scored_from_payload, slug


def cosine_from_score(score: float, engine: str) -> float:
    """Invert OpenSearch's ``cosinesimil`` score transform back to cosine similarity."""
    if engine == "lucene":  # score = (1 + cos) / 2
        return 2.0 * score - 1.0
    return 2.0 - 1.0 / score if score > 0 else -1.0  # faiss/nmslib: 1 / (1 + (1 - cos))


@register("vector_index", "opensearch")
class OpenSearchVectorIndex(VectorIndex):
    """OpenSearch k-NN (HNSW, cosine) with the ACL/status/scope filters inside the knn clause.

    Default index: ``<index_prefix>_<slug(model)>_<dim>`` (blue/green per model). With an explicit
    ``index_name`` the index is used as-is and may be shared with the ``opensearch`` lexical index
    (create the vector side first: ``index.knn`` is a creation-time setting; the default
    ``Services.startup`` order does). ``engine``: ``lucene`` (default) or ``faiss``.
    ``refresh=True`` makes writes searchable immediately (tests); leave it off in production.
    """

    def __init__(
        self,
        url: str = os_.DEFAULT_URL,
        index_name: str | None = None,
        index_prefix: str = "ragkit",
        engine: str = "lucene",
        m: int = 16,
        ef_construction: int = 128,
        ef_search: int = 100,
        shards: int = 1,
        replicas: int = 0,
        username: str | None = None,
        password: str | None = None,
        verify_certs: bool = True,
        ca_certs: str | None = None,
        timeout: float = 30.0,
        refresh: bool = False,
        batch_size: int = 200,
    ):
        if engine not in ("lucene", "faiss"):
            raise ConfigError(f"unsupported k-NN engine {engine!r} (lucene | faiss)")
        self.conn = os_.OpenSearchConnection(
            url, username, password, verify_certs, ca_certs, timeout
        )
        self.explicit_index = index_name
        self.index_prefix = index_prefix
        self.engine, self.m = engine, m
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.shards, self.replicas = shards, replicas
        self.refresh = refresh
        self.batch_size = batch_size
        self.index: str | None = index_name
        self.dimension: int | None = None

    async def aclose(self) -> None:
        await self.conn.close()

    async def healthcheck(self) -> bool:
        return await self.conn.ping()

    async def ensure_schema(self, dimension: int, model_name: str) -> None:
        self.dimension = dimension
        self.index = self.explicit_index or f"{self.index_prefix}_{slug(model_name)}_{dimension}"
        knn = os_.knn_property(dimension, self.engine, self.m, self.ef_construction, self.ef_search)
        await os_.ensure_index(
            self.conn,
            self.index,
            synonym_rules=None,
            knn=knn,
            shards=self.shards,
            replicas=self.replicas,
            ef_search=self.ef_search,
        )

    def _index(self) -> str:
        if self.index is None:
            raise RuntimeError("ensure_schema() must be called before using the opensearch index")
        return self.index

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        index = self._index()
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            for c in batch:
                if c.embedding is not None and len(c.embedding) != self.dimension:
                    raise ValueError(
                        f"embedding has {len(c.embedding)} dims, index expects {self.dimension}"
                    )
            await os_.bulk_write(
                self.conn, os_.bulk_upsert_actions(index, batch, with_embedding=True), self.refresh
            )

    async def delete_document(self, document_id: UUID) -> None:
        await os_.delete_document(self.conn, self._index(), document_id, self.refresh)

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        await os_.update_access(
            self.conn, self._index(), document_id, acl, status.value, self.refresh
        )

    async def search(
        self, embedding: Sequence[float], filters: SearchFilters, k: int
    ) -> list[ScoredChunk]:
        index = self._index()
        if not filters.principals or not filters.statuses or k <= 0:
            return []
        if len(embedding) != self.dimension:
            raise ValueError(f"query has {len(embedding)} dims, index expects {self.dimension}")
        body: dict[str, Any] = {
            "size": k,
            "_source": {"excludes": ["embedding", "meta_kv"]},
            "query": {
                "knn": {
                    "embedding": {
                        "vector": [float(x) for x in embedding],
                        "k": k,
                        "filter": {"bool": {"filter": os_.filter_clauses(filters)}},
                    }
                }
            },
        }
        resp = await self.conn.call(self.conn.client.search, index=index, body=body)
        return [
            scored_from_payload(h["_source"], cosine_from_score(h["_score"], self.engine))
            for h in resp["hits"]["hits"]
        ]
