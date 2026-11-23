from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from ragkit.core.interfaces import LexicalIndex
from ragkit.core.models import DocumentStatus, IndexedChunk, ScoredChunk, SearchFilters
from ragkit.core.registry import register
from ragkit.indexing import _opensearch as os_
from ragkit.indexing._common import scored_from_payload
from ragkit.indexing.text import SynonymMap


@register("lexical_index", "opensearch")
class OpenSearchLexicalIndex(LexicalIndex):
    """BM25 on a French analyzer (elision, folding, light stemming, stop) with a ``synonym_graph``.

    ``synonyms``: inline dict/list or YAML path (see ``SynonymMap``), applied at search time only,
    so changing them never requires a reindex. Codes (``ISO-27001``) are kept as one token *and*
    split. ``index_name`` (default ``ragkit_lexical``) can point to the same index as the
    ``opensearch`` vector index: writes are partial updates, so both sides merge their fields.
    ``refresh=True`` makes writes searchable immediately (tests).
    """

    def __init__(
        self,
        url: str = os_.DEFAULT_URL,
        index_name: str = "ragkit_lexical",
        synonyms: Any = None,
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
        self.conn = os_.OpenSearchConnection(
            url, username, password, verify_certs, ca_certs, timeout
        )
        self.index = index_name
        self.synonym_rules = SynonymMap.load(synonyms).solr_rules()
        self.shards, self.replicas = shards, replicas
        self.refresh = refresh
        self.batch_size = batch_size

    async def aclose(self) -> None:
        await self.conn.close()

    async def healthcheck(self) -> bool:
        return await self.conn.ping()

    async def ensure_schema(self) -> None:
        await os_.ensure_index(
            self.conn,
            self.index,
            synonym_rules=self.synonym_rules,
            knn=None,
            shards=self.shards,
            replicas=self.replicas,
        )

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        for i in range(0, len(chunks), self.batch_size):
            await os_.bulk_write(
                self.conn,
                os_.bulk_upsert_actions(self.index, chunks[i : i + self.batch_size], False),
                self.refresh,
            )

    async def delete_document(self, document_id: UUID) -> None:
        await os_.delete_document(self.conn, self.index, document_id, self.refresh)

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        await os_.update_access(self.conn, self.index, document_id, acl, status.value, self.refresh)

    async def search(self, query: str, filters: SearchFilters, k: int) -> list[ScoredChunk]:
        if not query.strip() or not filters.principals or not filters.statuses or k <= 0:
            return []
        body = {
            "size": k,
            "_source": {"excludes": ["embedding", "meta_kv"]},
            "query": {
                "bool": {
                    "must": [{"match": {"content": {"query": query, "operator": "or"}}}],
                    "filter": os_.filter_clauses(filters),
                }
            },
        }
        resp = await self.conn.call(self.conn.client.search, index=self.index, body=body)
        return [scored_from_payload(h["_source"], h["_score"]) for h in resp["hits"]["hits"]]
