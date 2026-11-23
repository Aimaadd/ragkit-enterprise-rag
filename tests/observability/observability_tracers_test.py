from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest

from ragkit.core import registry
from ragkit.core.config import ComponentConfig
from ragkit.observability.tracers.composite import CompositeTracer
from ragkit.observability.tracers.langfuse import LangfuseTracer
from ragkit.observability.tracers.logging import LoggingTracer
from ragkit.observability.tracers.otel import OtelTracer


class FakeLangfuse:
    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail = fail
        self.flushed = False
        self.closed = False

    def _rec(self, kind: str, **kw: Any) -> None:
        if self.fail:
            raise ConnectionError("langfuse down")
        self.calls.append((kind, kw))

    def trace(self, **kw: Any) -> None:
        self._rec("trace", **kw)

    def span(self, **kw: Any) -> None:
        self._rec("span", **kw)

    def generation(self, **kw: Any) -> None:
        self._rec("generation", **kw)

    def event(self, **kw: Any) -> None:
        self._rec("event", **kw)

    def flush(self) -> None:
        self.flushed = True

    def shutdown(self) -> None:
        self.closed = True

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [kw for k, kw in self.calls if k == kind]


async def test_langfuse_nested_spans_map_to_trace_span_generation():
    client = FakeLangfuse()
    tracer = LangfuseTracer(client=client)
    async with tracer.span("chat", question="Quel plafond repas ?", user_id="u1") as root:
        async with tracer.span("retrieve", k=5) as ret:
            ret.set(n_chunks=4)
            ret.event("rerank_done", kept=3)
        async with tracer.span("llm") as llm:
            llm.set(model="m1", tokens_in=100, tokens_out=20, output="25 €")
        root.set(answer="25 €", conversation_id="c1")

    (trace,) = client.of("trace")
    assert trace["user_id"] == "u1" and trace["session_id"] == "c1"
    assert trace["input"] == "Quel plafond repas ?" and trace["output"] == "25 €"
    (retrieval,) = [s for s in client.of("span") if s["name"] == "retrieve"]
    (gen,) = client.of("generation")
    assert gen["model"] == "m1"
    assert gen["usage"] == {"input": 100, "output": 20, "unit": "TOKENS"}
    assert retrieval["metadata"] == {"k": 5, "n_chunks": 4}
    root_span = next(s for s in client.of("span") if s["name"] == "chat")
    assert retrieval["parent_observation_id"] == root_span["id"]
    assert gen["parent_observation_id"] == root_span["id"]
    assert {c["trace_id"] for _, c in client.calls if "trace_id" in c} == {trace["id"]}
    assert client.of("event")[0]["name"] == "rerank_done"


async def test_langfuse_root_with_model_attribute_stays_a_span():
    client = FakeLangfuse()
    tracer = LangfuseTracer(client=client)
    async with tracer.span("rag.request", user_id="u") as root:
        async with tracer.span("generation") as gen:  # no model yet: still a generation by name
            gen.set(chars=10)
        root.set(model="m1", answered=True)
    assert [g["name"] for g in client.of("generation")] == ["generation"]
    assert {s["name"] for s in client.of("span")} == {"rag.request"}


async def test_langfuse_records_error_and_reraises():
    client = FakeLangfuse()
    tracer = LangfuseTracer(client=client)
    with pytest.raises(ValueError):
        async with tracer.span("chat"):
            raise ValueError("boom")
    assert client.of("span")[0]["level"] == "ERROR"
    assert "boom" in client.of("span")[0]["status_message"]


async def test_langfuse_down_never_breaks_request():
    tracer = LangfuseTracer(client=FakeLangfuse(fail=True))
    async with tracer.span("chat") as span:
        span.set(answer="ok")
    assert True  # no exception escaped


async def test_langfuse_sample_rate_zero_exports_nothing():
    client = FakeLangfuse()
    tracer = LangfuseTracer(client=client, sample_rate=0.0)
    async with tracer.span("chat"):
        async with tracer.span("child"):
            pass
    assert client.calls == []


async def test_langfuse_disabled_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    tracer = LangfuseTracer()
    assert not tracer.enabled
    async with tracer.span("x") as s:
        s.set(a=1)
    await tracer.aclose()


async def test_langfuse_redacts_secrets_in_attributes():
    client = FakeLangfuse()
    tracer = LangfuseTracer(client=client)
    async with tracer.span("chat", api_key="sk-supersecretvalue1234567890", note="Bearer abcdefghijklmnop"):
        pass
    meta = client.of("span")[0]["metadata"]
    assert "supersecret" not in str(meta)
    assert "abcdefghijklmnop" not in str(meta)


async def test_langfuse_aclose_flushes():
    client = FakeLangfuse()
    tracer = LangfuseTracer(client=client)
    await tracer.aclose()
    assert client.flushed and client.closed


async def test_logging_tracer_emits_line_per_span_with_duration(caplog):
    tracer = LoggingTracer(level="INFO")
    with caplog.at_level(logging.INFO, logger="ragkit.trace"):
        async with tracer.span("chat", question="q") as root:
            async with tracer.span("retrieve"):
                await asyncio.sleep(0.01)
            root.event("done")
    records = [r for r in caplog.records if r.name == "ragkit.trace"]
    assert [r.span for r in records] == ["retrieve", "chat"]
    child, parent = records
    assert child.duration_ms >= 5
    assert child.parent_id == parent.span_id and child.trace_id == parent.trace_id
    assert parent.attributes == {"question": "q"} and parent.events == ["done"]


async def test_logging_tracer_marks_errors(caplog):
    tracer = LoggingTracer()
    with caplog.at_level(logging.INFO, logger="ragkit.trace"), pytest.raises(RuntimeError):
        async with tracer.span("chat"):
            raise RuntimeError("bad")
    rec = caplog.records[-1]
    assert rec.status == "error" and rec.levelno == logging.ERROR


async def test_concurrent_requests_get_distinct_traces(caplog):
    tracer = LoggingTracer()

    async def one(i: int) -> None:
        async with tracer.span("chat", i=i):
            await asyncio.sleep(0.001 * (3 - i))
            async with tracer.span("step"):
                pass

    with caplog.at_level(logging.INFO, logger="ragkit.trace"):
        await asyncio.gather(*(one(i) for i in range(3)))
    steps = [r for r in caplog.records if r.span == "step"]
    chats = {r.span_id: r for r in caplog.records if r.span == "chat"}
    assert len({r.trace_id for r in steps}) == 3
    assert all(chats[s.parent_id].trace_id == s.trace_id for s in steps)


async def test_otel_tracer_nested_spans_in_memory():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    tracer = OtelTracer(exporter=exporter, service_name="ragkit-test")
    with pytest.raises(KeyError):
        async with tracer.span("chat", question="q", tokens_in=3, extra={"a": 1}) as root:
            async with tracer.span("llm", model="m1"):
                pass
            root.event("evt", n=1)
            raise KeyError("x")
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert spans["llm"].parent.span_id == spans["chat"].context.span_id
    assert spans["chat"].attributes["question"] == "q"
    assert spans["chat"].attributes["extra"] == '{"a": 1}'
    assert spans["chat"].resource.attributes["service.name"] == "ragkit-test"
    assert spans["chat"].events[0].name == "evt"
    assert spans["chat"].status.status_code.name == "ERROR"
    await tracer.aclose()


async def test_otel_without_endpoint_is_harmless(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    tracer = OtelTracer()
    async with tracer.span("x") as s:
        s.set(a=1)
    await tracer.aclose()


async def test_composite_fans_out_and_isolates_failures():
    good = FakeLangfuse()
    broken = LangfuseTracer(client=FakeLangfuse(fail=True))
    tracer = CompositeTracer(tracers=[broken, LangfuseTracer(client=good)])
    async with tracer.span("chat", user_id="u") as span:
        span.set(answer="a")
    assert good.of("trace")[0]["output"] == "a"
    await tracer.aclose()


async def test_composite_builds_children_from_config_via_registry():
    tracer = registry.create(
        "tracer",
        ComponentConfig(
            type="composite",
            options={"tracers": [{"type": "noop"}, {"type": "logging", "options": {"level": "DEBUG"}}]},
        ),
    )
    assert len(tracer.tracers) == 2
    async with tracer.span("x") as s:
        s.set(a=1)
        s.event("e")


def test_registry_resolves_all_tracers():
    for name in ("noop", "logging", "langfuse", "otel", "composite"):
        assert registry.resolve("tracer", name).registry_name == name


def test_composite_rejects_nesting():
    with pytest.raises(ValueError):
        CompositeTracer(tracers=[{"type": "composite"}])
