"""Tracer that exports nothing but still feeds Prometheus (stage latencies, guardrails, ingestion).

Use it instead of ``noop`` when no tracing backend is configured yet dashboards and alerts are
expected to work::

    observability:
      tracer: { type: metrics }
"""

from __future__ import annotations

from ragkit.core.registry import register
from ragkit.observability.tracers._base import SpanState, StateTracer


@register("tracer", "metrics")
class MetricsTracer(StateTracer):
    """Span-derived metrics only (see ``ragkit.observability.span_metrics``)."""

    def __init__(self) -> None:
        super().__init__(sample_rate=0.0)

    def export(self, state: SpanState) -> None:
        return None
