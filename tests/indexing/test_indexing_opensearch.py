"""OpenSearch specifics: shared index, analyzer, synonym updates (needs RAGKIT_INTEGRATION=1)."""

import uuid

import pytest

from ragkit.core.errors import ConfigError
from ragkit.core.models import DocumentStatus, SearchFilters
from ragkit.indexing import _opensearch as os_
from ragkit.indexing.lexical.opensearch import OpenSearchLexicalIndex
from ragkit.indexing.text import SynonymMap
from ragkit.indexing.vector.opensearch import OpenSearchVectorIndex, cosine_from_score

F = SearchFilters(principals=["public"])
URL = "http://localhost:9200"


def test_cosine_from_score_inverts_engine_transforms():
    assert cosine_from_score(1.0, "lucene") == pytest.approx(1.0)
    assert cosine_from_score(0.5, "lucene") == pytest.approx(0.0)
    assert cosine_from_score(1.0, "faiss") == pytest.approx(1.0)
    assert cosine_from_score(0.5, "faiss") == pytest.approx(0.0)


def test_filter_clauses_shape():
    f = SearchFilters(principals=["a"], metadata={"k": 1, "t": ["x", "y"]})
    clauses = os_.filter_clauses(f)
    assert {"terms": {"acl": ["a"]}} in clauses
    assert {"term": {"meta_kv": "k=n:1"}} in clauses and {"term": {"meta_kv": "t=s:y"}} in clauses


def test_synonym_rules_are_folded():
    rules = SynonymMap.load({"RH": ["Ressources Humaines"]}).solr_rules()
    assert rules == ["rh, ressources humaines"]
    assert "ragkit_synonyms" in os_.analysis_settings(rules)["filter"]
    assert "ragkit_synonyms" not in os_.analysis_settings(None)["filter"]


@pytest.fixture
async def names():
    created = []
    clients = []

    def new(prefix: str) -> str:
        name = f"ragkit_test_{prefix}_{uuid.uuid4().hex[:8]}"
        created.append(name)
        return name

    yield new, clients
    conn = os_.OpenSearchConnection(URL)
    for n in created:
        await conn.call(conn.client.indices.delete, index=n, ignore_unavailable=True)
    await conn.close()


@pytest.mark.integration
async def test_shared_index_merges_vector_and_lexical_fields(
    names, dataset, embed_chunks, hash_embedder
):
    new, _ = names
    name = new("shared")
    vec = OpenSearchVectorIndex(url=URL, index_name=name, refresh=True)
    lex = OpenSearchLexicalIndex(
        url=URL, index_name=name, synonyms={"rh": ["ressources humaines"]}, refresh=True
    )
    await vec.ensure_schema(64, "hash-contract")
    await lex.ensure_schema()
    chunks = await embed_chunks(dataset.all())
    await lex.upsert([c.model_copy(update={"embedding": None}) for c in chunks])  # lexical first...
    await vec.upsert(chunks)  # ...then vectors are merged into the same documents
    count = await vec.conn.call(vec.conn.client.count, index=name)
    assert count["count"] == len(chunks)  # one doc per chunk
    src = await vec.conn.call(vec.conn.client.get, index=name, id=str(dataset["conges"].id))
    assert "embedding" in src["_source"] and src["_source"]["content"] == dataset["conges"].content
    q = await hash_embedder.embed_query(dataset["conges"].content)
    assert (await vec.search(q, F, 1))[0].chunk_id == dataset["conges"].id
    assert (await lex.search("RH", F, 1))[0].chunk_id == dataset["synonym"].id
    # an ACL change through one side is visible to the other
    await lex.update_document_access(
        dataset["conges"].document_id, ["group:x"], DocumentStatus.ACTIVE
    )
    assert dataset["conges"].id not in {r.chunk_id for r in await vec.search(q, F, 10)}
    await lex.delete_document(dataset["iso"].document_id)
    assert (await vec.conn.call(vec.conn.client.count, index=name))["count"] == len(chunks) - 3
    await vec.aclose()
    await lex.aclose()


@pytest.mark.integration
async def test_lexical_first_then_vector_needs_knn_enabled_index(names):
    new, _ = names
    name = new("lexfirst")
    lex = OpenSearchLexicalIndex(url=URL, index_name=name)
    await lex.ensure_schema()
    vec = OpenSearchVectorIndex(url=URL, index_name=name)
    with pytest.raises(ConfigError, match="knn"):
        await vec.ensure_schema(64, "m")
    await lex.aclose()
    await vec.aclose()


@pytest.mark.integration
async def test_dimension_mismatch_on_existing_index(names):
    new, _ = names
    name = new("dim")
    a = OpenSearchVectorIndex(url=URL, index_name=name)
    await a.ensure_schema(8, "m")
    await a.ensure_schema(8, "m")  # idempotent
    with pytest.raises(ConfigError, match="dimension"):
        await OpenSearchVectorIndex(url=URL, index_name=name).ensure_schema(16, "m")
    await a.aclose()


@pytest.mark.integration
async def test_default_index_name_is_per_model(names):
    new, _ = names
    prefix = new("pfx")
    a = OpenSearchVectorIndex(url=URL, index_prefix=prefix)
    await a.ensure_schema(8, "BAAI/bge-m3")
    assert a.index == f"{prefix}_baai_bge_m3_8"
    b = OpenSearchVectorIndex(url=URL, index_prefix=prefix)
    await b.ensure_schema(4, "other")
    exists = await a.conn.call(a.conn.client.indices.exists, index=f"{prefix}_other_4")
    assert exists
    for i in (a, b):
        await i.conn.call(i.conn.client.indices.delete, index=i.index)
        await i.aclose()


@pytest.mark.integration
async def test_analyzers_keep_codes_fold_accents_and_expand_synonyms(names):
    new, _ = names
    name = new("analyze")
    lex = OpenSearchLexicalIndex(url=URL, index_name=name, synonyms={"rh": ["ressources humaines"]})
    await lex.ensure_schema()
    c = lex.conn

    async def analyze(analyzer: str, text: str) -> list[str]:
        r = await c.call(
            c.client.indices.analyze, index=name, body={"analyzer": analyzer, "text": text}
        )
        return [t["token"] for t in r["tokens"]]

    toks = await analyze(os_.ANALYZER, "L'électricité des ISO-27001, PRC-042 et v3.2 (documents)")
    for t in ("iso-27001", "iso", "27001", "prc-042", "v3.2"):
        assert t in toks
    assert not any("'" in t or "é" in t for t in toks) and "des" not in toks and "et" not in toks
    assert await analyze(os_.ANALYZER, "documents") == await analyze(os_.ANALYZER, "document")
    assert await analyze(os_.ANALYZER, "RH") == ["rh"]  # no synonyms at index time
    search_toks = await analyze(os_.SEARCH_ANALYZER, "RH")
    assert "rh" in search_toks and "humain" in search_toks  # graph: rh | ressources humaines
    await lex.aclose()


@pytest.mark.integration
async def test_synonyms_can_change_without_reindexing(names, chunk_factory):
    new, _ = names
    name = new("syn")
    a = OpenSearchLexicalIndex(url=URL, index_name=name, refresh=True)
    await a.ensure_schema()
    c = chunk_factory("Configurer l'authentification unique pour tous les employés")
    await a.upsert([c])
    assert await a.search("SSO", F, 5) == []
    b = OpenSearchLexicalIndex(
        url=URL, index_name=name, synonyms=[["sso", "authentification unique"]], refresh=True
    )
    await b.ensure_schema()  # closes/updates/opens the index analysis, documents stay
    assert [r.chunk_id for r in await b.search("SSO", F, 5)] == [c.id]
    await a.aclose()
    await b.aclose()


@pytest.mark.integration
async def test_faiss_engine(names, chunk_factory):
    new, _ = names
    idx = OpenSearchVectorIndex(url=URL, index_name=new("faiss"), engine="faiss", refresh=True)
    await idx.ensure_schema(4, "m")
    c = chunk_factory("x")
    await idx.upsert([c.model_copy(update={"embedding": [1, 0, 0, 0]})])
    other = chunk_factory("y")
    await idx.upsert([other.model_copy(update={"embedding": [0, 1, 0, 0]})])
    res = await idx.search([1, 0.1, 0, 0], F, 2)
    assert res[0].chunk_id == c.id and 0.9 < res[0].score <= 1.0 and res[1].score < 0.2
    await idx.aclose()


def test_bad_engine_rejected():
    with pytest.raises(ConfigError):
        OpenSearchVectorIndex(engine="nmslib")
