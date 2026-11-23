"""Memory backends specifics: persistence across processes, BM25 behaviour, registry wiring."""

import asyncio
import os

import numpy as np
import pytest

from ragkit.core import registry
from ragkit.core.config import ComponentConfig
from ragkit.core.models import SearchFilters
from ragkit.indexing.lexical.memory import MemoryLexicalIndex
from ragkit.indexing.vector.memory import MemoryVectorIndex

DIM, MODEL = 64, "hash-contract"
F = SearchFilters(principals=["public"])


async def test_vector_persist_roundtrip_between_processes(
    tmp_path, dataset, embed_chunks, hash_embedder
):
    path = tmp_path / "data" / "vectors.npz"
    writer = MemoryVectorIndex(persist_path=str(path))
    await writer.startup()
    await writer.ensure_schema(DIM, MODEL)
    chunks = await embed_chunks(dataset.all())
    await writer.upsert(chunks)
    await writer.aclose()  # flush
    assert path.exists() and not [p for p in path.parent.iterdir() if p.suffix == ".tmp"]
    with np.load(path) as npz:  # plain npz: matrix + JSON records blob
        assert npz["matrix"].shape == (len(chunks), DIM)

    reader = MemoryVectorIndex(persist_path=str(path))  # "serve" process
    await reader.startup()
    await reader.ensure_schema(DIM, MODEL)
    assert len(reader) == len(chunks)
    res = await reader.search(await hash_embedder.embed_query(dataset["conges"].content), F, 3)
    assert res[0].chunk_id == dataset["conges"].id and res[0].metadata == {"confidential": False}


async def test_vector_debounced_save_and_reload_on_change(
    tmp_path, chunk_factory, embed_chunks, hash_embedder
):
    path = str(tmp_path / "v.npz")
    ingest = MemoryVectorIndex(persist_path=path, save_debounce=0.05)
    serve = MemoryVectorIndex(persist_path=path)
    await ingest.ensure_schema(DIM, MODEL)
    await serve.startup()
    await serve.ensure_schema(DIM, MODEL)
    q = await hash_embedder.embed_query("alpha beta")
    assert await serve.search(q, F, 3) == []

    [c] = await embed_chunks([chunk_factory("alpha beta gamma")])
    await ingest.upsert([c])
    assert not os.path.exists(path)  # noqa: ASYNC240 - debounced, not yet written
    await asyncio.sleep(0.4)
    assert os.path.exists(path)  # noqa: ASYNC240
    # the serving process notices the new file without restart
    assert [r.chunk_id for r in await serve.search(q, F, 3)] == [c.id]
    await ingest.delete_document(c.document_id)
    await ingest.aclose()
    assert await serve.search(q, F, 3) == []


async def test_vector_drops_stale_content_when_model_changes(tmp_path, chunk_factory, embed_chunks):
    path = str(tmp_path / "v.npz")
    a = MemoryVectorIndex(persist_path=path)
    await a.ensure_schema(DIM, MODEL)
    await a.upsert(await embed_chunks([chunk_factory("x")]))
    await a.aclose()
    b = MemoryVectorIndex(persist_path=path)
    await b.startup()
    assert len(b) == 1
    await b.ensure_schema(32, "other-model")  # blue/green: old vectors are unusable
    assert len(b) == 0
    await b.upsert([chunk_factory("y").model_copy(update={"embedding": [0.1] * 32})])
    assert len(b) == 1


async def test_vector_row_swapping_on_delete_keeps_results_correct(
    chunk_factory, embed_chunks, hash_embedder
):
    idx = MemoryVectorIndex()
    await idx.ensure_schema(DIM, MODEL)
    chunks = await embed_chunks(
        [chunk_factory(f"sujet unique numéro {w}") for w in ("a", "b", "c", "d")]
    )
    await idx.upsert(chunks)
    await idx.delete_document(chunks[0].document_id)
    await idx.delete_document(chunks[2].document_id)
    assert len(idx) == 2
    for keep in (chunks[1], chunks[3]):
        res = await idx.search(await hash_embedder.embed_query(keep.content), F, 1)
        assert res[0].chunk_id == keep.id and res[0].score == pytest.approx(1.0, abs=1e-5)


async def test_lexical_persist_roundtrip_and_reload(tmp_path, dataset):
    path = str(tmp_path / "lexical.json")
    ingest = MemoryLexicalIndex(persist_path=path, language="fr", save_debounce=0.05)
    serve = MemoryLexicalIndex(persist_path=path, language="fr")
    await serve.startup()
    await ingest.upsert(dataset.all())
    await asyncio.sleep(0.4)
    res = await serve.search("congés payés vingt-cinq", F, 3)  # picked up without restart
    assert res[0].chunk_id == dataset["conges"].id
    await ingest.delete_document(dataset["conges"].document_id)
    await ingest.aclose()
    assert dataset["conges"].id not in {
        r.chunk_id for r in await serve.search("congés payés", F, 10)
    }
    fresh = MemoryLexicalIndex(persist_path=path)
    await fresh.startup()
    assert len(fresh) == len(dataset.all()) - 3


async def test_bm25_properties(chunk_factory):
    idx = MemoryLexicalIndex()
    docs = {
        "short": chunk_factory("sauvegarde"),
        "long": chunk_factory("sauvegarde " + "remplissage " * 40),
        "rare": chunk_factory("licorne"),
        "common": chunk_factory("sauvegarde licorne"),
        "repeat": chunk_factory("sauvegarde sauvegarde sauvegarde sauvegarde"),
    }
    for i in range(6):
        docs[f"filler{i}"] = chunk_factory("sauvegarde quotidienne")
    await idx.upsert(list(docs.values()))
    res = await idx.search("sauvegarde", F, 20)
    order = [r.chunk_id for r in res]
    assert order.index(docs["short"].id) < order.index(docs["long"].id)  # length normalization
    assert order.index(docs["repeat"].id) < order.index(docs["short"].id)  # tf counts, saturating
    both = await idx.search("sauvegarde licorne", F, 20)
    top = [r.chunk_id for r in both]
    assert set(top[:2]) == {docs["common"].id, docs["rare"].id}  # best: rare term / both terms
    assert top.index(docs["rare"].id) < top.index(docs["short"].id)  # rare outweighs the frequent


async def test_lexical_synonyms_from_yaml_file(tmp_path, chunk_factory):
    yaml_path = tmp_path / "syn.yaml"
    yaml_path.write_text("synonyms:\n  - [sso, authentification unique]\n")
    idx = MemoryLexicalIndex(synonyms=str(yaml_path))
    c = chunk_factory("Configurer l'authentification unique pour les employés")
    await idx.upsert([c, chunk_factory("Tout autre sujet")])
    assert [r.chunk_id for r in await idx.search("SSO", F, 5)] == [c.id]
    assert [r.chunk_id for r in await MemoryLexicalIndex().search("SSO", F, 5)] == []


@pytest.mark.parametrize(
    ("kind", "name", "options"),
    [
        ("vector_index", "memory", {"persist_path": "./data/demo/vectors.npz"}),
        ("lexical_index", "memory", {"persist_path": "./data/demo/lexical.json", "language": "fr"}),
    ],
)
def test_demo_config_options_build(kind, name, options):
    """Exactly the options of config/ragkit.demo.yaml."""
    obj = registry.create(kind, ComponentConfig(type=name, options=options))
    assert obj.registry_name == "memory"
