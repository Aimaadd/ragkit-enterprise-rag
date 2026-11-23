import json
import math
import sys
import types

import httpx
import pytest
import respx

from ragkit.core import registry
from ragkit.core.config import ComponentConfig
from ragkit.core.errors import ConfigError, MissingDependencyError
from ragkit.indexing._http import EmbeddingError
from ragkit.indexing.embedders.cohere import CohereEmbedder
from ragkit.indexing.embedders.hash import HashEmbedder
from ragkit.indexing.embedders.openai_compatible import OpenAICompatibleEmbedder
from ragkit.indexing.embedders.sentence_transformers import SentenceTransformersEmbedder


def cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


# --------------------------------------------------------------------------- hash


async def test_hash_is_deterministic_normalized_and_sized():
    e = HashEmbedder()
    assert (e.dimension, e.model_name) == (384, "hash-384")
    a, b = await e.embed_documents(["Les congés payés", "Les congés payés"])
    assert a == b == await e.embed_query("Les congés payés")
    assert len(a) == 384 and math.isclose(math.sqrt(cos(a, a)), 1.0, rel_tol=1e-9)
    assert await HashEmbedder(dimension=32).embed_query("x") != await e.embed_query("x")
    assert await e.embed_documents([]) == []


async def test_hash_similarity_is_lexical_ish():
    e = HashEmbedder()
    q = await e.embed_query("combien de jours de congés payés ?")
    near = await e.embed_query("Les congés payés sont de 25 jours par an")
    far = await e.embed_query("Le budget prévisionnel est validé chaque trimestre")
    assert cos(q, near) > cos(q, far) + 0.2
    # stemming/accents: plural + accent variations stay close
    assert (
        cos(
            await e.embed_query("document électrique"), await e.embed_query("documents electriques")
        )
        > 0.8
    )
    # codes survive
    c = await e.embed_query("PRC-042")
    assert cos(c, await e.embed_query("la procédure PRC-042 est obligatoire")) > cos(
        c, await e.embed_query("la procédure PRC-043 est obligatoire")
    )


async def test_hash_large_batch_uses_thread():
    e = HashEmbedder(dimension=64)
    out = await e.embed_documents([f"texte {i}" for i in range(40)])
    assert len(out) == 40 and out[3] == await e.embed_query("texte 3")


# --------------------------------------------------------------------------- openai-compatible


def embeddings_response(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    inputs = body["input"]
    data = [{"index": i, "embedding": [float(len(t)), 1.0, 0.0, 0.0]} for i, t in enumerate(inputs)]
    return httpx.Response(200, json={"data": data[::-1]})  # unordered on purpose


def make(**kw) -> OpenAICompatibleEmbedder:
    kw.setdefault("model", "test-model")
    kw.setdefault("dimension", 4)
    kw.setdefault("retry_backoff", 0.0)
    return OpenAICompatibleEmbedder(**kw)


@respx.mock
async def test_openai_batches_order_auth_and_normalization():
    route = respx.post("https://api.openai.com/v1/embeddings").mock(side_effect=embeddings_response)
    e = make(api_key="sk-test", batch_size=2)
    out = await e.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert route.call_count == 3
    first = route.calls[0].request
    assert first.headers["authorization"] == "Bearer sk-test"
    assert json.loads(first.content) == {"input": ["a", "bb"], "model": "test-model"}
    assert [round(v[0] / v[1], 3) for v in out] == [1, 2, 3, 4, 5]  # order preserved
    assert all(math.isclose(cos(v, v), 1.0) for v in out)
    await e.aclose()


@respx.mock
async def test_openai_raw_vectors_when_normalize_false_and_dimensions_param(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    route = respx.post("http://tei:8080/v1/embeddings").mock(side_effect=embeddings_response)
    e = make(base_url="http://tei:8080/v1/", normalize=False, send_dimensions=True)
    out = await e.embed_query("abc")
    assert out == [3.0, 1.0, 0.0, 0.0]
    assert json.loads(route.calls[0].request.content)["dimensions"] == 4
    # the env key is only used for api.openai.com, never sent to a self-hosted base_url
    assert "authorization" not in route.calls[0].request.headers


@respx.mock
async def test_openai_key_from_env_and_extra_headers(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    route = respx.post("https://api.openai.com/v1/embeddings").mock(side_effect=embeddings_response)
    await make(extra_headers={"X-Org": "acme"}).embed_query("x")
    h = route.calls[0].request.headers
    assert h["authorization"] == "Bearer env-key" and h["x-org"] == "acme"


@respx.mock
async def test_openai_e5_prefixes_default_and_override():
    route = respx.post("https://api.openai.com/v1/embeddings").mock(side_effect=embeddings_response)
    e = make(model="multilingual-e5-large", dimension=4)
    await e.embed_query("q")
    await e.embed_documents(["d"])
    sent = [json.loads(c.request.content)["input"][0] for c in route.calls]
    assert sent == ["query: q", "passage: d"]
    n = route.call_count
    e2 = make(model="multilingual-e5-large", query_prefix="", document_prefix="doc: ")
    await e2.embed_query("q")
    await e2.embed_documents(["d"])
    assert [json.loads(c.request.content)["input"][0] for c in route.calls][n:] == ["q", "doc: d"]


@respx.mock
async def test_openai_azure_mode():
    route = respx.post("https://res.openai.azure.com/openai/deployments/emb-prod/embeddings").mock(
        side_effect=embeddings_response
    )
    e = make(
        base_url="https://res.openai.azure.com",
        api_key="az",
        api_version="2024-02-01",
        deployment="emb-prod",
    )
    await e.embed_query("x")
    req = route.calls[0].request
    assert req.url.params["api-version"] == "2024-02-01"
    assert req.headers["api-key"] == "az" and "authorization" not in req.headers
    assert "model" not in json.loads(req.content)


@respx.mock
async def test_openai_retries_on_429_and_5xx_then_succeeds():
    route = respx.post("https://api.openai.com/v1/embeddings").mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "0"}, text="slow down"),
            httpx.Response(503, text="oops"),
            httpx.ConnectError("boom"),
            embeddings_response,
        ]
    )
    out = await make(max_retries=5).embed_query("abc")
    assert route.call_count == 4 and len(out) == 4


@respx.mock
async def test_openai_gives_up_and_does_not_retry_4xx():
    respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(500, text="x")
    )
    with pytest.raises(EmbeddingError, match="Giving up"):
        await make(max_retries=2).embed_query("abc")


@respx.mock
async def test_openai_does_not_retry_4xx():
    route = respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(401, text="bad key")
    )
    with pytest.raises(EmbeddingError, match="401"):
        await make(max_retries=5).embed_query("abc")
    assert route.call_count == 1


@respx.mock
async def test_openai_dimension_mismatch_and_bad_payload():
    respx.post("https://api.openai.com/v1/embeddings").mock(side_effect=embeddings_response)
    with pytest.raises(EmbeddingError, match="returned 4 dims"):
        await make(dimension=8).embed_query("x")
    respx.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(200, json={"x": 1})
    )
    with pytest.raises(EmbeddingError, match="Unexpected"):
        await make().embed_query("x")


def test_openai_known_and_required_dimensions():
    assert make(model="text-embedding-3-small", dimension=None).dimension == 1536
    assert make(model="text-embedding-3-large", dimension=None).dimension == 3072
    assert make(model="BAAI/bge-m3", dimension=None).dimension == 1024
    assert make(model="bge-m3:latest", dimension=None).dimension == 1024
    assert make(model="nomic-embed-text", dimension=None).dimension == 768
    assert make(model="mistral-embed", dimension=None).dimension == 1024
    assert make(model="text-embedding-3-small", dimension=256).dimension == 256
    with pytest.raises(ConfigError):
        make(model="mystery", dimension=None)


# --------------------------------------------------------------------------- cohere


@respx.mock
async def test_cohere_input_types_batches_and_shape():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        vecs = [[1.0, 2.0, 2.0] for _ in body["texts"]]
        return httpx.Response(200, json={"embeddings": {"float": vecs}})

    route = respx.post("https://api.cohere.com/v2/embed").mock(side_effect=handler)
    e = CohereEmbedder(model="my-model", dimension=3, api_key="co", batch_size=2, retry_backoff=0.0)
    docs = await e.embed_documents(["a", "b", "c"])
    q = await e.embed_query("q")
    assert route.call_count == 3
    bodies = [json.loads(c.request.content) for c in route.calls]
    assert [b["input_type"] for b in bodies] == [
        "search_document",
        "search_document",
        "search_query",
    ]
    assert bodies[0]["embedding_types"] == ["float"] and bodies[0]["model"] == "my-model"
    assert route.calls[0].request.headers["authorization"] == "Bearer co"
    assert len(docs) == 3 and q == pytest.approx([1 / 3, 2 / 3, 2 / 3])
    assert CohereEmbedder().dimension == 1024
    assert CohereEmbedder(model="embed-v4.0", output_dimension=512).dimension == 512
    assert CohereEmbedder(batch_size=1000).batch_size == 96
    await e.aclose()


@respx.mock
async def test_cohere_bad_shape():
    respx.post("https://api.cohere.com/v2/embed").mock(
        return_value=httpx.Response(200, json={"embeddings": {"float": [[1.0, 2.0]]}})
    )
    with pytest.raises(EmbeddingError):
        await CohereEmbedder(dimension=3).embed_query("x")


# --------------------------------------------------------------------------- sentence-transformers


async def test_sentence_transformers_lazy_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # simulate not installed
    e = SentenceTransformersEmbedder(model="BAAI/bge-m3")  # construction needs no import
    assert e.dimension == 1024
    with pytest.raises(MissingDependencyError):
        await e.embed_query("x")


async def test_sentence_transformers_with_fake_module(monkeypatch):
    calls = []

    class FakeModel:
        def __init__(self, name, device=None, trust_remote_code=False):
            calls.append(("init", name, device))

        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, texts, **kw):
            calls.append(("encode", list(texts), kw["normalize_embeddings"], kw["batch_size"]))
            return [[float(len(t)), 0.0, 1.0] for t in texts]

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeModel)
    )
    e = SentenceTransformersEmbedder(model="my/e5-model", device="cpu", batch_size=8)
    assert e.dimension == 3  # unknown model: loaded to find out
    q = await e.embed_query("ab")
    docs = await e.embed_documents(["a", "bb"])
    assert calls[0] == ("init", "my/e5-model", "cpu")
    assert calls[1][1] == ["query: ab"] and calls[2][1] == ["passage: a", "passage: bb"]
    assert calls[2][2:] == (True, 8) and q == [9.0, 0.0, 1.0] and len(docs) == 2
    assert sum(1 for c in calls if c[0] == "init") == 1
    assert await e.embed_documents([]) == []


# --------------------------------------------------------------------------- registry


@pytest.mark.parametrize(
    ("name", "options", "cls"),
    [
        ("hash", {"dimension": 384}, HashEmbedder),
        (
            "openai_compatible",
            {"base_url": "http://x/v1", "model": "bge-m3", "dimension": 1024},
            OpenAICompatibleEmbedder,
        ),
        ("cohere", {"api_key": "k"}, CohereEmbedder),
        ("sentence_transformers", {"model": "BAAI/bge-m3"}, SentenceTransformersEmbedder),
    ],
)
def test_embedders_are_registered_and_built_from_yaml_options(name, options, cls):
    emb = registry.create("embedder", ComponentConfig(type=name, options=options))
    assert isinstance(emb, cls) and emb.dimension > 0 and emb.model_name
