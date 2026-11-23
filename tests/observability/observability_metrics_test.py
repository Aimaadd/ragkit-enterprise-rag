from __future__ import annotations

import json

import pytest

from ragkit.observability import metrics


@pytest.fixture(autouse=True)
def _prices():
    metrics.configure_prices({})
    yield
    metrics.configure_prices({})


def _value(body: bytes, name: str, **labels: str) -> float:
    for line in body.decode().splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            if all(f'{k}="{v}"' in line for k, v in labels.items()):
                return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name}{labels} not found")


def test_render_latest_contract():
    body, content_type = metrics.render_latest()
    assert isinstance(body, bytes)
    assert content_type.startswith("text/plain")


def test_request_chat_ingestion_stage_metrics():
    before, _ = metrics.render_latest()
    metrics.observe_request("/v1/chat", 200, 0.12)
    metrics.observe_chat(True, 2.0, 1000, 200, "test-model-a")
    metrics.observe_chat(False, 0.5, None, None, None)
    metrics.observe_ingestion("samples", "upserted", 3)
    metrics.observe_ingestion("samples", "failed")
    metrics.observe_stage("rerank", 0.03)
    body, _ = metrics.render_latest()
    assert _value(body, "ragkit_http_requests_total", route="/v1/chat", status="200") >= 1
    assert _value(body, "ragkit_chat_requests_total", answered="true") >= 1
    assert _value(body, "ragkit_chat_requests_total", answered="false") >= 1
    assert _value(body, "ragkit_llm_tokens_total", model="test-model-a", direction="input") == 1000
    assert _value(body, "ragkit_ingestion_documents_total", connector="samples", outcome="upserted") == 3
    assert _value(body, "ragkit_ingestion_documents_total", connector="samples", outcome="failed") == 1
    assert _value(body, "ragkit_stage_duration_seconds_count", stage="rerank") == 1
    assert _value(body, "ragkit_index_last_sync_timestamp_seconds", connector="samples") > 0
    assert before is not None


def test_cost_counter_uses_price_table_with_prefix_and_default():
    metrics.configure_prices(
        {"cost-model": {"input": 2.0, "output": 10.0}, "cost-big": [5, 20], "default": [1, 1]}
    )
    assert metrics.estimate_cost("cost-model", 1_000_000, 100_000) == pytest.approx(3.0)
    assert metrics.estimate_cost("cost-model-2025-01", 1_000_000, 0) == pytest.approx(2.0)
    assert metrics.estimate_cost("unknown", 1_000_000, 1_000_000) == pytest.approx(2.0)
    metrics.observe_chat(True, 1.0, 1_000_000, 100_000, "cost-model")
    body, _ = metrics.render_latest()
    assert _value(body, "ragkit_llm_cost_usd_total", model="cost-model") >= 3.0


def test_no_price_means_no_cost():
    assert metrics.estimate_cost("anything", 10, 10) == 0.0


def test_prices_from_env_inline_and_file(monkeypatch, tmp_path):
    monkeypatch.setenv(metrics.PRICES_ENV, json.dumps({"envm": [1, 2]}))
    metrics._prices_loaded = False
    assert metrics.price_for("envm") == (1.0, 2.0)
    f = tmp_path / "prices.yaml"
    f.write_text("filem: {input: 3, output: 4}\n")
    monkeypatch.setenv(metrics.PRICES_ENV, str(f))
    metrics._prices_loaded = False
    assert metrics.price_for("filem") == (3.0, 4.0)


def test_invalid_price_entries_are_ignored():
    metrics.configure_prices({"bad": "oops", "good": [1, 2]})
    assert metrics.price_for("bad") is None
    assert metrics.price_for("good") == (1.0, 2.0)


def test_extras_do_not_raise_and_appear():
    metrics.observe_feedback(-1, "obsolete_source")
    metrics.observe_llm_error("m", "timeout")
    metrics.observe_guardrail("prompt_injection", "blocked")
    metrics.observe_eval({"recall_at_k": 0.9})
    body, _ = metrics.render_latest()
    assert _value(body, "ragkit_feedback_total", score="negative", kind="obsolete_source") >= 1
    assert _value(body, "ragkit_eval_metric", metric="recall_at_k") == 0.9


def test_noop_fallback_when_prometheus_missing(monkeypatch):
    monkeypatch.setattr(metrics, "_PROM", False)
    metrics.observe_request("/x", 200, 0.1)
    metrics.observe_chat(True, 1, 1, 1, "m")
    assert metrics.render_latest()[0] == b""
    assert metrics.metrics_enabled() is False


# --------------------------------------------------------------------------- span-derived metrics


def _sample(name: str, labels: dict[str, str]) -> float:
    from prometheus_client.parser import text_string_to_metric_families

    body, _ = metrics.render_latest()
    for family in text_string_to_metric_families(body.decode()):
        for s in family.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                return s.value
    return 0.0


async def test_tracers_feed_prometheus_from_pipeline_spans():
    from ragkit.observability.tracers.composite import CompositeTracer
    from ragkit.observability.tracers.logging import LoggingTracer
    from ragkit.observability.tracers.metrics import MetricsTracer

    pytest.importorskip("prometheus_client")
    cases = [MetricsTracer(), LoggingTracer(sample_rate=0.0), CompositeTracer([LoggingTracer(), LoggingTracer()])]
    for index, tracer in enumerate(cases):
        connector = f"conn-{index}"
        stage = {"stage": "retrieve"}
        before_stage = _sample("ragkit_stage_duration_seconds_count", stage)
        before_block = _sample("ragkit_guardrail_events_total", {"guardrail": "input", "action": "blocked"})
        before_err = _sample("ragkit_llm_errors_total", {"model": "m1"})
        async with tracer.span("rag.request"):
            async with tracer.span("retrieval"):
                pass
            async with tracer.span("guardrails.input") as span:
                span.set(allowed=False, reasons=["injection"])
            with pytest.raises(RuntimeError):
                async with tracer.span("generation") as span:
                    span.set(model="m1")
                    raise RuntimeError("llm down")
        async with tracer.span("ingestion.sync", connector=connector) as span:
            span.set(upserted=3, unchanged=1, deleted=0, acl_updated=0, failed=2, fatal=False)
        # exactly one update per span, whatever the sampling or the number of children
        assert _sample("ragkit_stage_duration_seconds_count", stage) == before_stage + 1
        assert _sample("ragkit_guardrail_events_total", {"guardrail": "input", "action": "blocked"}) == before_block + 1
        assert _sample("ragkit_llm_errors_total", {"model": "m1"}) == before_err + 1
        assert _sample("ragkit_ingestion_documents_total", {"connector": connector, "outcome": "upserted"}) == 3
        assert _sample("ragkit_ingestion_documents_total", {"connector": connector, "outcome": "failed"}) == 2
        assert _sample("ragkit_index_last_sync_timestamp_seconds", {"connector": connector}) > 0


async def test_otel_tracer_emits_span_metrics_once():
    pytest.importorskip("prometheus_client")
    pytest.importorskip("opentelemetry.sdk")
    from ragkit.observability.tracers.otel import OtelTracer

    tracer = OtelTracer(console=False)
    before = _sample("ragkit_stage_duration_seconds_count", {"stage": "rerank"})
    async with tracer.span("rerank"):
        pass
    assert _sample("ragkit_stage_duration_seconds_count", {"stage": "rerank"}) == before + 1
