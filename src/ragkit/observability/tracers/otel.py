"""OpenTelemetry tracer exporting spans over OTLP (Tempo, Jaeger, Datadog agent, collector...).

Uses a private ``TracerProvider`` (never the process-global one) so it cannot collide with
auto-instrumentation. Context propagation relies on OpenTelemetry's contextvars, so nested
``async with tracer.span(...)`` blocks form one trace.

Options: ``endpoint`` (default: ``OTEL_EXPORTER_OTLP_ENDPOINT``), ``protocol`` (``grpc`` |
``http``), ``headers`` (dict), ``insecure`` (grpc only), ``service_name`` (default ``ragkit``),
``service_version``, ``environment``, ``sample_rate`` (parent-based ratio sampler),
``console`` (also print spans), ``exporter`` (a ready ``SpanExporter``, used with a synchronous
processor; for tests).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.interfaces import Span, Tracer
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.observability.redact import redact
from ragkit.observability.span_metrics import observe_span

log = get_logger(__name__)


def _to_otel_value(value: Any) -> Any:
    if isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, list | tuple) and all(isinstance(v, str | bool | int | float) for v in value):
        return list(value)
    try:
        return json.dumps(value, default=str, ensure_ascii=False)
    except Exception:
        return str(value)


class OtelSpan(Span):
    def __init__(self, span: Any):
        self._span = span
        self.attributes: dict[str, Any] = {}  # mirror, used for span-derived metrics

    def set(self, **attributes: Any) -> None:
        try:
            self.attributes.update(attributes)
            for key, value in redact(attributes).items():
                if value is not None:
                    self._span.set_attribute(key, _to_otel_value(value))
        except Exception:
            log.debug("otel set failed", exc_info=True)

    def event(self, name: str, **attributes: Any) -> None:
        try:
            clean = {k: _to_otel_value(v) for k, v in redact(attributes).items() if v is not None}
            self._span.add_event(name, clean)
        except Exception:
            log.debug("otel event failed", exc_info=True)


@register("tracer", "otel")
class OtelTracer(Tracer):
    #: feed span-derived Prometheus metrics (``composite`` turns it off and emits once itself)
    emit_metrics: bool = True

    def __init__(
        self,
        endpoint: str | None = None,
        protocol: str = "grpc",
        headers: dict[str, str] | None = None,
        insecure: bool | None = None,
        service_name: str = "ragkit",
        service_version: str | None = None,
        environment: str | None = None,
        sample_rate: float = 1.0,
        console: bool = False,
        exporter: Any = None,
    ):
        sdk_trace = optional_import("opentelemetry.sdk.trace", "observability")
        export = optional_import("opentelemetry.sdk.trace.export", "observability")
        resources = optional_import("opentelemetry.sdk.resources", "observability")
        sampling = optional_import("opentelemetry.sdk.trace.sampling", "observability")

        attrs = {"service.name": service_name}
        if service_version:
            attrs["service.version"] = service_version
        if environment:
            attrs["deployment.environment"] = environment
        self._provider = sdk_trace.TracerProvider(
            resource=resources.Resource.create(attrs),
            sampler=sampling.ParentBased(sampling.TraceIdRatioBased(min(max(sample_rate, 0), 1))),
        )
        endpoint = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or None
        if exporter is not None:
            self._provider.add_span_processor(export.SimpleSpanProcessor(exporter))
        elif endpoint:
            self._provider.add_span_processor(
                export.BatchSpanProcessor(self._build_exporter(endpoint, protocol, headers, insecure))
            )
        else:
            log.warning("No OTLP endpoint configured; otel spans are not exported")
        if console:
            self._provider.add_span_processor(export.BatchSpanProcessor(export.ConsoleSpanExporter()))
        self._tracer = self._provider.get_tracer("ragkit")

    @staticmethod
    def _build_exporter(
        endpoint: str, protocol: str, headers: dict[str, str] | None, insecure: bool | None
    ) -> Any:
        if protocol.lower().startswith("http"):
            mod = optional_import("opentelemetry.exporter.otlp.proto.http.trace_exporter", "observability")
            return mod.OTLPSpanExporter(endpoint=endpoint, headers=headers)
        mod = optional_import("opentelemetry.exporter.otlp.proto.grpc.trace_exporter", "observability")
        kwargs: dict[str, Any] = {"endpoint": endpoint, "headers": headers}
        if insecure is not None:
            kwargs["insecure"] = insecure
        return mod.OTLPSpanExporter(**kwargs)

    @asynccontextmanager
    async def span(self, name: str, **attributes: Any) -> AsyncIterator[Span]:
        # start_as_current_span records exceptions and sets ERROR status, then re-raises.
        started = time.perf_counter()
        wrapper: OtelSpan | None = None
        error: str | None = None
        try:
            with self._tracer.start_as_current_span(name) as otel_span:
                wrapper = OtelSpan(otel_span)
                wrapper.set(**attributes)
                yield wrapper
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if self.emit_metrics:
                observe_span(name, time.perf_counter() - started, wrapper.attributes if wrapper else {}, error)

    async def aclose(self) -> None:
        try:
            self._provider.force_flush(timeout_millis=5000)
            self._provider.shutdown()
        except Exception:
            log.warning("OpenTelemetry shutdown failed", exc_info=True)
