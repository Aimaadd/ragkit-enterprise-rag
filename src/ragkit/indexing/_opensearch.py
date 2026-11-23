"""OpenSearch plumbing shared by the vector (k-NN) and lexical (BM25) indexes.

Both can target the same index (same ``index_name``): documents are written with partial
updates (``doc_as_upsert``) so each side only owns its fields.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from ragkit.core.errors import ConfigError, optional_import
from ragkit.core.models import IndexedChunk, SearchFilters
from ragkit.core.observability import get_logger
from ragkit.indexing._common import MAX_ORD, MIN_ORD, chunk_payload, metadata_terms
from ragkit.indexing.text import ELISION_ARTICLES, STOPWORDS_EN, STOPWORDS_FR

log = get_logger(__name__)

ANALYZER = "ragkit_french"
SEARCH_ANALYZER = "ragkit_french_search"
DEFAULT_URL = "http://localhost:9200"


class OpenSearchConnection:
    """Sync opensearch-py client; every call is dispatched with ``asyncio.to_thread``."""

    def __init__(
        self,
        url: str = DEFAULT_URL,
        username: str | None = None,
        password: str | None = None,
        verify_certs: bool = True,
        ca_certs: str | None = None,
        timeout: float = 30.0,
    ):
        self.url, self.username, self.password = url, username, password
        self.verify_certs, self.ca_certs, self.timeout = verify_certs, ca_certs, timeout
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            mod = optional_import("opensearchpy", "opensearch")
            kwargs: dict[str, Any] = {
                "hosts": [self.url],
                "timeout": self.timeout,
                "verify_certs": self.verify_certs,
                "ssl_show_warn": False,
                "max_retries": 3,
                "retry_on_timeout": True,
            }
            if self.username:
                kwargs["http_auth"] = (self.username, self.password or "")
            if self.ca_certs:
                kwargs["ca_certs"] = self.ca_certs
            self._client = mod.OpenSearch(**kwargs)
        return self._client

    async def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(fn, *args, **kwargs)

    async def close(self) -> None:
        if self._client is not None:
            client, self._client = self._client, None
            await asyncio.to_thread(client.close)

    async def ping(self) -> bool:
        try:
            return bool(await self.call(self.client.ping))
        except Exception:
            return False


# --------------------------------------------------------------------------- index definition


def analysis_settings(synonym_rules: Sequence[str] | None = None) -> dict[str, Any]:
    """French analyzer: elision, accent folding, code-preserving word delimiter, stop, stemmer.

    The search-time analyzer additionally applies a ``synonym_graph`` built from ``synonym_rules``
    (folded ``"a, b c"`` lines, see ``SynonymMap.solr_rules``).
    """
    filters: dict[str, Any] = {
        "ragkit_elision": {
            "type": "elision",
            "articles": list(ELISION_ARTICLES),
            "articles_case": True,
        },
        "ragkit_wd": {
            "type": "word_delimiter_graph",
            "preserve_original": True,
            "split_on_case_change": False,
            "split_on_numerics": False,
            "stem_english_possessive": False,
        },
        "ragkit_stop": {"type": "stop", "stopwords": sorted(STOPWORDS_FR | STOPWORDS_EN)},
        "ragkit_stemmer": {"type": "stemmer", "language": "light_french"},
    }
    base = ["lowercase", "ragkit_elision", "asciifolding"]
    tail = ["ragkit_wd", "ragkit_stop", "ragkit_stemmer"]
    analyzers: dict[str, Any] = {
        ANALYZER: {"type": "custom", "tokenizer": "ragkit_tokenizer", "filter": [*base, *tail]},
    }
    if synonym_rules:
        filters["ragkit_synonyms"] = {
            "type": "synonym_graph",
            "synonyms": list(synonym_rules),
            "updateable": True,
        }
        analyzers[SEARCH_ANALYZER] = {
            "type": "custom",
            "tokenizer": "ragkit_tokenizer",
            "filter": [*base, "ragkit_synonyms", *tail],
        }
    else:
        analyzers[SEARCH_ANALYZER] = analyzers[ANALYZER]
    return {
        "tokenizer": {
            "ragkit_tokenizer": {"type": "pattern", "pattern": "[^\\p{L}\\p{N}\\-._/']+"}
        },
        "filter": filters,
        "analyzer": analyzers,
    }


def base_properties() -> dict[str, Any]:
    kw = {"type": "keyword"}
    return {
        "content": {"type": "text", "analyzer": ANALYZER, "search_analyzer": SEARCH_ANALYZER},
        "document_id": kw,
        "kind": kw,
        "source_system": kw,
        "language": kw,
        "status": kw,
        "acl": kw,
        "meta_kv": kw,
        "valid_from": {"type": "long"},
        "valid_to": {"type": "long"},
    }


def knn_property(
    dimension: int, engine: str, m: int, ef_construction: int, ef_search: int
) -> dict[str, Any]:
    params: dict[str, Any] = {"m": m, "ef_construction": ef_construction}
    if engine == "lucene":
        pass
    else:
        params["ef_search"] = ef_search
    return {
        "type": "knn_vector",
        "dimension": dimension,
        "method": {
            "name": "hnsw",
            "space_type": "cosinesimil",
            "engine": engine,
            "parameters": params,
        },
    }


def build_index_body(
    *,
    synonym_rules: Sequence[str] | None,
    knn: dict[str, Any] | None,
    shards: int,
    replicas: int,
    ef_search: int = 100,
) -> dict[str, Any]:
    index: dict[str, Any] = {"number_of_shards": shards, "number_of_replicas": replicas}
    props = base_properties()
    if knn is not None:
        index["knn"] = True
        index["knn.algo_param.ef_search"] = ef_search
        props["embedding"] = knn
    return {
        "settings": {"index": index, "analysis": analysis_settings(synonym_rules)},
        # unmapped payload fields (title, url, chunk_metadata...) are only kept in _source
        "mappings": {"dynamic": False, "properties": props},
    }


def _existing(resp: dict[str, Any], name: str) -> dict[str, Any]:
    return next(iter(resp.values())) if name not in resp else resp[name]


async def ensure_index(
    conn: OpenSearchConnection,
    name: str,
    *,
    synonym_rules: Sequence[str] | None,
    knn: dict[str, Any] | None,
    shards: int = 1,
    replicas: int = 0,
    ef_search: int = 100,
) -> None:
    """Create the index, or reconcile an existing (possibly shared) one.

    ``synonym_rules=None`` means "the caller does not manage synonyms": existing ones are kept.
    """
    c = conn.client
    if not await conn.call(c.indices.exists, index=name):
        body = build_index_body(
            synonym_rules=synonym_rules,
            knn=knn,
            shards=shards,
            replicas=replicas,
            ef_search=ef_search,
        )
        try:
            await conn.call(c.indices.create, index=name, body=body)
            log.info("opensearch index %s created", name)
            return
        except Exception as exc:
            if "resource_already_exists" not in str(exc):  # concurrent creator
                raise

    info = _existing(await conn.call(c.indices.get, index=name), name)
    settings = info.get("settings", {}).get("index", {})
    existing_analysis = settings.get("analysis", {})
    existing_rules = (
        existing_analysis.get("filter", {}).get("ragkit_synonyms", {}).get("synonyms") or []
    )
    wanted_rules = list(synonym_rules) if synonym_rules is not None else list(existing_rules)
    needs_analysis = ANALYZER not in existing_analysis.get("analyzer", {}) or (
        synonym_rules is not None and sorted(wanted_rules) != sorted(existing_rules)
    )
    if needs_analysis:
        log.info("opensearch index %s: updating analysis (close/open)", name)
        await conn.call(c.indices.close, index=name)
        try:
            await conn.call(
                c.indices.put_settings,
                index=name,
                body={"analysis": analysis_settings(wanted_rules)},
            )
        finally:
            await conn.call(c.indices.open, index=name)

    props = base_properties()
    if knn is not None:
        existing_emb = info.get("mappings", {}).get("properties", {}).get("embedding")
        if existing_emb is None:
            if str(settings.get("knn", "false")).lower() != "true":
                raise ConfigError(
                    f"OpenSearch index '{name}' exists without k-NN enabled (index.knn is static); "
                    "create the vector index first or use a different index_name"
                )
            props["embedding"] = knn
        elif existing_emb.get("dimension") != knn["dimension"]:
            raise ConfigError(
                f"OpenSearch index '{name}' has embedding dimension {existing_emb.get('dimension')},"
                f" expected {knn['dimension']}: use another index_name (blue/green)"
            )
    props.pop("content")  # analyzers are fixed at creation, do not touch
    await conn.call(c.indices.put_mapping, index=name, body={"properties": props})


# --------------------------------------------------------------------------- queries


def filter_clauses(f: SearchFilters) -> list[dict[str, Any]]:
    """Bool ``filter`` clauses equivalent to the SearchFilters contract."""
    clauses: list[dict[str, Any]] = [
        {"terms": {"status": [s.value for s in f.statuses]}},
        {"terms": {"acl": list(f.principals)}},
    ]
    if f.source_systems:
        clauses.append({"terms": {"source_system": list(f.source_systems)}})
    if f.document_ids:
        clauses.append({"terms": {"document_id": [str(i) for i in f.document_ids]}})
    if f.languages:
        clauses.append({"terms": {"language": list(f.languages)}})
    if f.kinds:
        clauses.append({"terms": {"kind": list(f.kinds)}})
    if f.valid_at is not None:
        o = f.valid_at.toordinal()
        clauses.append({"range": {"valid_from": {"gte": MIN_ORD, "lte": o}}})
        clauses.append({"range": {"valid_to": {"gte": o, "lte": MAX_ORD}}})
    clauses.extend({"term": {"meta_kv": t}} for t in metadata_terms(f.metadata))
    return clauses


def bulk_upsert_actions(
    index: str, chunks: Iterable[IndexedChunk], with_embedding: bool
) -> list[dict[str, Any]]:
    """NDJSON-style action list: partial update + ``doc_as_upsert`` per chunk."""
    actions: list[dict[str, Any]] = []
    for c in chunks:
        doc = chunk_payload(c)
        if with_embedding:
            if c.embedding is None:
                raise ValueError(f"chunk {c.id} has no embedding")
            doc["embedding"] = list(c.embedding)
        actions.append({"update": {"_index": index, "_id": str(c.id), "retry_on_conflict": 3}})
        actions.append({"doc": doc, "doc_as_upsert": True})
    return actions


async def bulk_write(
    conn: OpenSearchConnection, actions: list[dict[str, Any]], refresh: bool
) -> None:
    if not actions:
        return
    resp = await conn.call(conn.client.bulk, body=actions, refresh=refresh)
    if resp.get("errors"):
        errors = [
            item["update"]["error"] for item in resp["items"] if item.get("update", {}).get("error")
        ]
        raise RuntimeError(f"OpenSearch bulk upsert failed for {len(errors)} items: {errors[:2]}")


async def delete_document(
    conn: OpenSearchConnection, index: str, document_id: Any, refresh: bool
) -> None:
    await conn.call(
        conn.client.delete_by_query,
        index=index,
        body={"query": {"term": {"document_id": str(document_id)}}},
        conflicts="proceed",
        refresh=refresh,
    )


async def update_access(
    conn: OpenSearchConnection,
    index: str,
    document_id: Any,
    acl: list[str],
    status: str,
    refresh: bool,
) -> None:
    await conn.call(
        conn.client.update_by_query,
        index=index,
        body={
            "query": {"term": {"document_id": str(document_id)}},
            "script": {
                "lang": "painless",
                "source": "ctx._source.acl = params.acl; ctx._source.status = params.status",
                "params": {"acl": list(acl), "status": status},
            },
        },
        conflicts="proceed",
        refresh=refresh,
    )
