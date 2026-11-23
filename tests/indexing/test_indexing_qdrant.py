"""Qdrant specifics (server tests need RAGKIT_INTEGRATION=1; embedded mode runs always)."""

import uuid

import pytest

from ragkit.core.errors import ConfigError
from ragkit.core.models import DocumentStatus, SearchFilters
from ragkit.indexing.vector.qdrant import QdrantIndex

F = SearchFilters(principals=["public"])
URL = "http://localhost:6333"


def test_option_validation():
    with pytest.raises(ConfigError):
        QdrantIndex(quantization="pq")
    assert QdrantIndex(quantization="none").quantization is None


async def test_embedded_payload_layout_and_access_update(chunk_factory):
    idx = QdrantIndex(location=":memory:")
    await idx.ensure_schema(4, "My Model/v1")
    await idx.ensure_schema(4, "My Model/v1")  # idempotent
    assert idx.collection == "ragkit_my_model_v1_4"
    c = chunk_factory(
        "texte",
        acl=["public", "group:a"],
        doc_metadata={"dept": "RH", "lvl": 2},
        metadata={"tag": ["a", "b"]},
    )
    await idx.upsert([c.model_copy(update={"embedding": [3, 4, 0, 0]})])
    [point] = await idx.client.retrieve(idx.collection, ids=[str(c.id)], with_vectors=True)
    p = point.payload
    assert (
        p["acl"] == ["public", "group:a"]
        and p["status"] == "active"
        and p["document_id"] == str(c.document_id)
    )
    assert set(p["meta_kv"]) == {"dept=s:RH", "lvl=n:2", "tag=s:a", "tag=s:b"}
    assert p["valid_from"] == 0 and p["valid_to"] == 9_999_999  # unbounded sentinels
    assert point.vector == pytest.approx([0.6, 0.8, 0, 0])  # stored normalized
    await idx.update_document_access(c.document_id, ["group:z"], DocumentStatus.OBSOLETE)
    [point] = await idx.client.retrieve(idx.collection, ids=[str(c.id)])
    assert point.payload["acl"] == ["group:z"] and point.payload["status"] == "obsolete"
    await idx.aclose()


async def test_embedded_dimension_mismatch_on_existing_collection():
    idx = QdrantIndex(location=":memory:", collection="fixed")
    await idx.ensure_schema(4, "m")
    other = QdrantIndex(location=":memory:", collection="fixed")
    other._client = idx._client  # same embedded storage
    with pytest.raises(ConfigError, match="dimension"):
        await other.ensure_schema(8, "m")
    await idx.aclose()


@pytest.mark.integration
async def test_server_scalar_quantization_and_payload_indexes(chunk_factory):
    name = f"ragkit_test_q_{uuid.uuid4().hex[:8]}"
    idx = QdrantIndex(url=URL, collection=name, quantization="scalar", m=24, ef_construction=64)
    try:
        await idx.ensure_schema(4, "m")
        info = await idx.client.get_collection(name)
        assert info.config.quantization_config is not None
        assert info.config.hnsw_config.m == 24
        schema = info.payload_schema
        for field in (
            "acl",
            "status",
            "source_system",
            "language",
            "kind",
            "document_id",
            "meta_kv",
        ):
            assert schema[field].data_type.value == "keyword"
        assert schema["valid_from"].data_type.value == "integer"
        a, b = chunk_factory("a"), chunk_factory("b")
        await idx.upsert(
            [
                a.model_copy(update={"embedding": [1, 0, 0, 0]}),
                b.model_copy(update={"embedding": [0, 1, 0, 0]}),
            ]
        )
        res = await idx.search([1, 0.05, 0, 0], F, 2)
        assert res[0].chunk_id == a.id and res[0].score > 0.95
    finally:
        await idx.client.delete_collection(name)
        await idx.aclose()


@pytest.mark.integration
async def test_server_collection_per_model(chunk_factory):
    prefix = f"ragkit_test_{uuid.uuid4().hex[:6]}"
    a, b = QdrantIndex(url=URL, prefix=prefix), QdrantIndex(url=URL, prefix=prefix)
    try:
        await a.ensure_schema(4, "model-a")
        await b.ensure_schema(8, "model-b")
        names = {c.name for c in (await a.client.get_collections()).collections}
        assert {f"{prefix}_model_a_4", f"{prefix}_model_b_8"} <= names
    finally:
        for i in (a, b):
            await i.client.delete_collection(i.collection)
            await i.aclose()
