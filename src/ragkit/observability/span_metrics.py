"""Derive Prometheus metrics from the spans emitted by the core pipeline.

The retrieval, generation and ingestion code only opens tracer spans; it does not call the
metric helpers. Every ragkit tracer (``logging``, ``langfuse``, ``otel``, ``metrics``,
``composite``) therefore feeds :func:`observe_span` when a span ends, which fills:

* ``ragkit_stage_duration_seconds{stage}`` for the known stage spans;
* ``ragkit_guardrail_events_total`` from ``guardrails.input|output`` spans (``allowed`` attribute);
* ``ragkit_llm_errors_total`` when the ``generation`` span ends with an exception;
* ``ragkit_ingestion_documents_total`` and ``ragkit_index_last_sync_timestamp_seconds`` from
  ``ingestion.sync`` spans (``upserted``/``unchanged``/``deleted``/``acl_updated``/``failed``).

It never raises. The ``noop`` tracer does not record anything: use ``type: metrics`` when no
tracing backend is wanted but dashboards and alerts are.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ragkit.core.observability import get_logger
from ragkit.observability import metrics

log = get_logger(__name__)

#: span name -> value of the ``stage`` label
STAGES: dict[str, str] = {
    "retrieval": "retrieve",
    "rewrite": "rewrite",
    "dense": "dense",
    "lexical": "lexical",
    "fusion": "fusion",
    "rerank": "rerank",
    "generation": "generate",
    "guardrails.input": "guardrails_input",
    "guardrails.output": "guardrails_output",
    "ingestion.parse": "parse",
    "ingestion.chunk": "chunk",
    "ingestion.enrich_step": "enrich",
    "ingestion.embed": "embed",
    "ingestion.upsert": "index",
}

_SYNC_OUTCOMES = ("upserted", "unchanged", "deleted", "acl_updated", "failed")


def observe_span(
    name: str,
    duration_seconds: float,
    attributes: Mapping[str, Any],
    error: str | None = None,
) -> None:
    """Translate one finished span into metric updates (best effort)."""
    try:
        stage = STAGES.get(name)
        if stage:
            metrics.observe_stage(stage, duration_seconds)
        if name.startswith("guardrails."):
            allowed = attributes.get("allowed")
            if allowed is not None:
                metrics.observe_guardrail(name.split(".", 1)[1], "allowed" if allowed else "blocked")
        elif name == "generation" and error:
            metrics.observe_llm_error(attributes.get("model"), error.split(":", 1)[0])
        elif name == "ingestion.sync":
            _observe_sync(attributes)
    except Exception:  # pragma: no cover - metrics must never break a request
        log.debug("span metrics failed for %s", name, exc_info=True)


def _observe_sync(attributes: Mapping[str, Any]) -> None:
    connector = str(attributes.get("connector") or "unknown")
    for outcome in _SYNC_OUTCOMES:
        count = attributes.get(outcome)
        if isinstance(count, int) and count > 0:
            metrics.observe_ingestion(connector, outcome, count)
    if attributes.get("fatal") is False:
        metrics.set_index_freshness(connector)
