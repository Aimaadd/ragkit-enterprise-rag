import json
from uuid import uuid4

import httpx
import pytest
import respx

from ragkit.core.config import ComponentConfig
from ragkit.core.errors import ConfigError, MissingDependencyError, RetrievalError
from ragkit.core.models import RetrievedChunk
from ragkit.core.registry import create
from ragkit.retrieval.rerankers.cross_encoder import CrossEncoderReranker
from ragkit.retrieval.rerankers.llm import LLMReranker
from ragkit.retrieval.testing import FakeLLM


def chunks(n: int = 4) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=uuid4(), document_id=uuid4(), score=1.0 - i / 10, content=f"passage {i}"
        )
        for i in range(n)
    ]


async def test_none_reranker_passthrough():
    r = create("reranker", ComponentConfig(type="none"))
    cs = chunks(5)
    out = await r.rerank("q", cs, 3)
    assert [c.chunk_id for c in out] == [c.chunk_id for c in cs[:3]]
    assert all(c.rerank_score is None for c in out)


@respx.mock
async def test_tei_batches_and_scores():
    route = respx.post("http://tei:80/rerank").mock(
        side_effect=lambda req: httpx.Response(
            200,
            json=[
                {"index": i, "score": 0.9 if text.endswith("3") else 0.1}
                for i, text in enumerate(json.loads(req.content)["texts"])
            ],
        )
    )
    r = create(
        "reranker",
        ComponentConfig(type="tei", options={"base_url": "http://tei:80", "batch_size": 2}),
    )
    cs = chunks(4)
    out = await r.rerank("question", cs, 2)
    assert route.call_count == 2  # 4 passages in batches of 2
    assert out[0].chunk_id == cs[3].chunk_id and out[0].rerank_score == pytest.approx(0.9)
    assert len(out) == 2
    await r.aclose()


@respx.mock
async def test_cohere_v2_request_and_parsing():
    route = respx.post("https://api.cohere.com/v2/rerank").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.8},
                    {"index": 0, "relevance_score": 0.3},
                ]
            },
        )
    )
    r = create("reranker", ComponentConfig(type="cohere", options={"api_key": "k"}))
    cs = chunks(3)
    out = await r.rerank("q", cs, 2)
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "rerank-v3.5" and body["top_n"] == 2 and len(body["documents"]) == 3
    assert route.calls[0].request.headers["authorization"] == "Bearer k"
    assert [c.chunk_id for c in out] == [cs[2].chunk_id, cs[0].chunk_id]
    assert out[0].score == pytest.approx(0.8)


@respx.mock
async def test_jina_and_voyage_formats():
    respx.post("https://api.jina.ai/v1/rerank").mock(
        return_value=httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.7}]})
    )
    voyage = respx.post("https://api.voyageai.com/v1/rerank").mock(
        return_value=httpx.Response(200, json={"data": [{"index": 0, "relevance_score": 0.6}]})
    )
    cs = chunks(2)
    jina = create("reranker", ComponentConfig(type="jina", options={"api_key": "k"}))
    assert (await jina.rerank("q", cs, 1))[0].chunk_id == cs[1].chunk_id
    vg = create("reranker", ComponentConfig(type="voyage", options={"api_key": "k"}))
    assert (await vg.rerank("q", cs, 1))[0].chunk_id == cs[0].chunk_id
    assert json.loads(voyage.calls[0].request.content)["top_k"] == 1


@respx.mock
async def test_http_error_raises_retrieval_error_after_retries():
    route = respx.post("https://api.cohere.com/v2/rerank").mock(
        return_value=httpx.Response(401, text="no")
    )
    r = create(
        "reranker", ComponentConfig(type="cohere", options={"api_key": "bad", "max_retries": 1})
    )
    with pytest.raises(RetrievalError):
        await r.rerank("q", chunks(2), 1)
    assert route.call_count == 1  # 401 is not retried


async def test_missing_key_is_a_config_error(monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.delenv("CO_API_KEY", raising=False)
    r = create("reranker", ComponentConfig(type="cohere"))
    with pytest.raises(ConfigError):
        await r.rerank("q", chunks(2), 1)


async def test_cross_encoder_needs_ml_extra():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(MissingDependencyError):
            await CrossEncoderReranker().rerank("q", chunks(2), 1)
    else:  # pragma: no cover
        pytest.skip("sentence-transformers installed")


async def test_cross_encoder_scoring_with_stub_model():
    class Stub:
        def predict(self, pairs, **kwargs):
            return [0.0 if "0" in p[1] else 4.0 for p in pairs]  # logits

    r = CrossEncoderReranker()
    r._model = Stub()
    cs = chunks(3)
    out = await r.rerank("q", cs, 2)
    assert 0.0 < out[0].rerank_score < 1.0
    assert out[0].rerank_score == pytest.approx(1 / (1 + 2.718281828**-4), rel=1e-3)
    assert cs[0].chunk_id not in [c.chunk_id for c in out]


async def test_llm_reranker_normalizes_scores():
    llm = FakeLLM(
        [
            '```json\n{"scores": [{"id": 1, "score": 2}, {"id": 2, "score": 10}, {"id": 3, "score": 5}]}\n```'
        ]
    )
    r = LLMReranker(llm=llm)
    cs = chunks(3)
    out = await r.rerank("q", cs, 2)
    assert [c.chunk_id for c in out] == [cs[1].chunk_id, cs[2].chunk_id]
    assert [c.rerank_score for c in out] == [1.0, 0.5]
    assert '<passage id="1">' in llm.calls[0][1].content


async def test_llm_reranker_binds_services_llm():
    class S:
        rewrite_llm = FakeLLM(['{"scores": [{"id": 1, "score": 9}]}'])

    r = LLMReranker()
    with pytest.raises(ConfigError):
        await r.rerank("q", chunks(1), 1)
    r.bind_services(S())
    assert (await r.rerank("q", chunks(1), 1))[0].rerank_score == pytest.approx(0.9)
