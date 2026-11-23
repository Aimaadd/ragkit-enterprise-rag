from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from ragkit.core.errors import ConfigError, optional_import
from ragkit.core.interfaces import VectorIndex
from ragkit.core.models import DocumentStatus, IndexedChunk, ScoredChunk, SearchFilters
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.indexing._common import (
    MAX_ORD,
    MIN_ORD,
    chunk_payload,
    l2_normalize,
    metadata_terms,
    scored_from_payload,
    slug,
)

log = get_logger(__name__)

KEYWORD_FIELDS = ("acl", "status", "source_system", "language", "kind", "document_id", "meta_kv")
INTEGER_FIELDS = ("valid_from", "valid_to")


@register("vector_index", "qdrant")
class QdrantIndex(VectorIndex):
    """Qdrant (HNSW, cosine), one collection per model: ``<prefix>_<slug(model)>_<dim>``.

    The payload carries everything needed for a ScoredChunk plus the filter fields (``acl``,
    ``status``, ``source_system``, ``language``, ``kind``, ``document_id``, ``valid_from`` /
    ``valid_to`` as day ordinals, and ``meta_kv``: typed ``key=value`` terms of the document and
    chunk metadata), all indexed. ``update_document_access`` is a ``set_payload`` by document.
    ``quantization="scalar"`` stores int8 vectors (kept in RAM) for large collections.
    ``location=":memory:"`` runs Qdrant embedded (tests).
    """

    def __init__(
        self,
        url: str | None = "http://localhost:6333",
        api_key: str | None = None,
        location: str | None = None,
        prefix: str = "ragkit",
        collection: str | None = None,
        m: int = 16,
        ef_construction: int = 128,
        ef_search: int = 100,
        quantization: str | None = None,
        on_disk: bool = False,
        prefer_grpc: bool = False,
        timeout: int = 30,
        batch_size: int = 256,
    ):
        if quantization not in (None, "none", "scalar"):
            raise ConfigError(f"unsupported quantization {quantization!r} (scalar | none)")
        self.url, self.api_key, self.location = url, api_key, location
        self.prefix, self.explicit_collection = prefix, collection
        self.m, self.ef_construction, self.ef_search = m, ef_construction, ef_search
        self.quantization = None if quantization == "none" else quantization
        self.on_disk, self.prefer_grpc = on_disk, prefer_grpc
        self.timeout, self.batch_size = timeout, batch_size
        self.collection: str | None = collection
        self.dimension: int | None = None
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            mod = optional_import("qdrant_client", "qdrant")
            if self.location:
                self._client = mod.AsyncQdrantClient(location=self.location)
            else:
                self._client = mod.AsyncQdrantClient(
                    url=self.url,
                    api_key=self.api_key,
                    prefer_grpc=self.prefer_grpc,
                    timeout=self.timeout,
                    check_compatibility=False,
                )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            client, self._client = self._client, None
            await client.close()

    async def healthcheck(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False

    async def ensure_schema(self, dimension: int, model_name: str) -> None:
        from qdrant_client import models as qm

        self.dimension = dimension
        name = self.explicit_collection or f"{self.prefix}_{slug(model_name)}_{dimension}"
        self.collection = name
        if not await self.client.collection_exists(name):
            quant = None
            if self.quantization == "scalar":
                quant = qm.ScalarQuantization(
                    scalar=qm.ScalarQuantizationConfig(
                        type=qm.ScalarType.INT8, quantile=0.99, always_ram=True
                    )
                )
            try:
                await self.client.create_collection(
                    collection_name=name,
                    vectors_config=qm.VectorParams(
                        size=dimension, distance=qm.Distance.COSINE, on_disk=self.on_disk
                    ),
                    hnsw_config=qm.HnswConfigDiff(m=self.m, ef_construct=self.ef_construction),
                    quantization_config=quant,
                )
            except Exception as exc:
                if "already exists" not in str(exc).lower():
                    raise
        else:
            info = await self.client.get_collection(name)
            vectors = info.config.params.vectors
            size = getattr(vectors, "size", None)
            if size is not None and size != dimension:
                raise ConfigError(
                    f"Qdrant collection '{name}' has dimension {size}, expected {dimension}"
                )
        if self.location:  # embedded mode has no payload indexes
            return
        for field in KEYWORD_FIELDS:
            await self.client.create_payload_index(
                name, field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD
            )
        for field in INTEGER_FIELDS:
            await self.client.create_payload_index(
                name, field_name=field, field_schema=qm.PayloadSchemaType.INTEGER
            )

    def _name(self) -> str:
        if self.collection is None:
            raise RuntimeError("ensure_schema() must be called before using the qdrant index")
        return self.collection

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        from qdrant_client import models as qm

        name = self._name()
        points = []
        for c in chunks:
            if c.embedding is None:
                raise ValueError(f"chunk {c.id} has no embedding")
            if len(c.embedding) != self.dimension:
                raise ValueError(
                    f"embedding has {len(c.embedding)} dims, collection expects {self.dimension}"
                )
            points.append(
                qm.PointStruct(
                    id=str(c.id), vector=l2_normalize(c.embedding), payload=chunk_payload(c)
                )
            )
        for i in range(0, len(points), self.batch_size):
            await self.client.upsert(name, points=points[i : i + self.batch_size], wait=True)

    @staticmethod
    def _document_filter(document_id: UUID):
        from qdrant_client import models as qm

        return qm.Filter(
            must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=str(document_id)))]
        )

    async def delete_document(self, document_id: UUID) -> None:
        from qdrant_client import models as qm

        await self.client.delete(
            self._name(),
            points_selector=qm.FilterSelector(filter=self._document_filter(document_id)),
            wait=True,
        )

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        await self.client.set_payload(
            self._name(),
            payload={"acl": list(acl), "status": status.value},
            points=self._document_filter(document_id),
            wait=True,
        )

    @staticmethod
    def _filter(f: SearchFilters):
        from qdrant_client import models as qm

        def any_of(key: str, values: list[str]):
            return qm.FieldCondition(key=key, match=qm.MatchAny(any=values))

        must: list[Any] = [
            any_of("status", [s.value for s in f.statuses]),
            any_of("acl", list(f.principals)),
        ]
        if f.source_systems:
            must.append(any_of("source_system", list(f.source_systems)))
        if f.document_ids:
            must.append(any_of("document_id", [str(i) for i in f.document_ids]))
        if f.languages:
            must.append(any_of("language", list(f.languages)))
        if f.kinds:
            must.append(any_of("kind", list(f.kinds)))
        if f.valid_at is not None:
            o = f.valid_at.toordinal()
            must.append(qm.FieldCondition(key="valid_from", range=qm.Range(gte=MIN_ORD, lte=o)))
            must.append(qm.FieldCondition(key="valid_to", range=qm.Range(gte=o, lte=MAX_ORD)))
        for term in metadata_terms(f.metadata):
            must.append(qm.FieldCondition(key="meta_kv", match=qm.MatchValue(value=term)))
        return qm.Filter(must=must)

    async def search(
        self, embedding: Sequence[float], filters: SearchFilters, k: int
    ) -> list[ScoredChunk]:
        from qdrant_client import models as qm

        name = self._name()
        if not filters.principals or not filters.statuses or k <= 0:
            return []
        if len(embedding) != self.dimension:
            raise ValueError(
                f"query has {len(embedding)} dims, collection expects {self.dimension}"
            )
        res = await self.client.query_points(
            name,
            query=l2_normalize(embedding),
            query_filter=self._filter(filters),
            limit=k,
            with_payload=True,
            search_params=None if self.location else qm.SearchParams(hnsw_ef=self.ef_search),
        )
        return [scored_from_payload(dict(p.payload or {}), p.score) for p in res.points]
