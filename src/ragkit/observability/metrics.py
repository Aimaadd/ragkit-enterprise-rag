"""Prometheus metrics with a no-op fallback when ``prometheus-client`` is not installed.

Public contract (used by the API, generation and ingestion modules)::

    render_latest() -> (body, content_type)        # GET /metrics
    observe_request(route, status, seconds)
    observe_chat(answered, seconds, tokens_in, tokens_out, model)
    observe_ingestion(connector, outcome, count=1)  # outcome: upserted|unchanged|deleted|failed|...
    observe_stage(stage, seconds)                   # rewrite|retrieve|rerank|generate|...

Extras (all optional to call): ``observe_feedback``, ``observe_llm_error``,
``observe_guardrail``, ``set_index_freshness``, ``observe_eval``, ``configure_prices``.

Cost estimation: ``observe_chat`` increments ``ragkit_llm_cost_usd_total`` using a per-model
price table (USD per million tokens). Configure it with ``configure_prices`` or the
``RAGKIT_MODEL_PRICES`` environment variable (inline JSON/YAML mapping, or a path to a
YAML/JSON file)::

    {"gpt-4o-mini": {"input": 0.15, "output": 0.60}, "claude-sonnet": [3.0, 15.0], "default": [1, 3]}

Lookup order: exact model name, longest matching prefix, ``default``. No entry -> no cost.
Prices are estimates for budgeting/alerting, not billing data.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from ragkit.core.observability import get_logger

log = get_logger(__name__)

try:  # pragma: no cover - exercised implicitly depending on the environment
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )
    from prometheus_client import ProcessCollector as _ProcessCollector

    _PROM = True
except ImportError:  # pragma: no cover
    _PROM = False

PRICES_ENV = "RAGKIT_MODEL_PRICES"
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0, 10.0, 20.0, 60.0)
STAGE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

Price = tuple[float, float]  # (input, output) USD per million tokens
_prices: dict[str, Price] = {}
_prices_loaded = False


# --------------------------------------------------------------------------- price table


def _parse_price(value: Any) -> Price:
    if isinstance(value, Mapping):
        return float(value.get("input", 0.0)), float(value.get("output", 0.0))
    if isinstance(value, list | tuple) and len(value) == 2:
        return float(value[0]), float(value[1])
    raise ValueError(f"invalid price entry: {value!r}")


def configure_prices(prices: Mapping[str, Any] | None) -> None:
    """Replace the per-model price table (USD per million tokens, ``input``/``output``)."""
    global _prices_loaded
    _prices.clear()
    for model, value in (prices or {}).items():
        try:
            _prices[str(model)] = _parse_price(value)
        except (ValueError, TypeError):
            log.warning("Ignoring invalid price entry for model %s", model)
    _prices_loaded = True


def _load_prices_from_env() -> None:
    global _prices_loaded
    _prices_loaded = True
    raw = os.environ.get(PRICES_ENV, "").strip()
    if not raw:
        return
    try:
        path = Path(raw)
        text = path.read_text(encoding="utf-8") if path.is_file() else raw
        configure_prices(yaml.safe_load(text) or {})
    except Exception:
        log.warning("Cannot parse %s; cost estimation disabled", PRICES_ENV)


def price_for(model: str | None) -> Price | None:
    if not _prices_loaded:
        _load_prices_from_env()
    if not _prices:
        return None
    if model:
        if model in _prices:
            return _prices[model]
        prefixes = [p for p in _prices if p != "default" and model.startswith(p)]
        if prefixes:
            return _prices[max(prefixes, key=len)]
    return _prices.get("default")


def estimate_cost(model: str | None, tokens_in: int | None, tokens_out: int | None) -> float:
    """Estimated USD cost of one LLM call (0.0 when the model has no price)."""
    price = price_for(model)
    if price is None:
        return 0.0
    return ((tokens_in or 0) * price[0] + (tokens_out or 0) * price[1]) / 1_000_000


# --------------------------------------------------------------------------- collectors

if _PROM:
    REGISTRY = CollectorRegistry(auto_describe=True)
    try:
        _ProcessCollector(registry=REGISTRY)
    except Exception:  # pragma: no cover - unsupported platform
        pass

    _HTTP_TOTAL = Counter(
        "ragkit_http_requests_total", "HTTP requests", ["route", "status"], registry=REGISTRY
    )
    _HTTP_SECONDS = Histogram(
        "ragkit_http_request_duration_seconds", "HTTP request latency", ["route"],
        buckets=LATENCY_BUCKETS, registry=REGISTRY,
    )
    _CHAT_TOTAL = Counter(
        "ragkit_chat_requests_total", "Chat requests by outcome", ["answered"], registry=REGISTRY
    )
    _CHAT_SECONDS = Histogram(
        "ragkit_chat_duration_seconds", "End-to-end chat latency", ["answered"],
        buckets=LATENCY_BUCKETS, registry=REGISTRY,
    )
    _TOKENS = Counter(
        "ragkit_llm_tokens_total", "LLM tokens", ["model", "direction"], registry=REGISTRY
    )
    _COST = Counter(
        "ragkit_llm_cost_usd_total", "Estimated LLM spend (USD)", ["model"], registry=REGISTRY
    )
    _LLM_ERRORS = Counter(
        "ragkit_llm_errors_total", "LLM call failures", ["model", "kind"], registry=REGISTRY
    )
    _INGEST = Counter(
        "ragkit_ingestion_documents_total", "Ingestion outcomes per connector",
        ["connector", "outcome"], registry=REGISTRY,
    )
    _STAGE = Histogram(
        "ragkit_stage_duration_seconds", "Latency per pipeline stage", ["stage"],
        buckets=STAGE_BUCKETS, registry=REGISTRY,
    )
    _FEEDBACK = Counter(
        "ragkit_feedback_total", "User feedback", ["score", "kind"], registry=REGISTRY
    )
    _GUARDRAIL = Counter(
        "ragkit_guardrail_events_total", "Guardrail decisions", ["guardrail", "action"],
        registry=REGISTRY,
    )
    _FRESHNESS = Gauge(
        "ragkit_index_last_sync_timestamp_seconds", "Unix time of the last successful sync",
        ["connector"], registry=REGISTRY,
    )
    _EVAL = Gauge(
        "ragkit_eval_metric", "Latest offline evaluation metrics", ["metric"], registry=REGISTRY
    )


def metrics_enabled() -> bool:
    return _PROM


def render_latest() -> tuple[bytes, str]:
    """Return ``(body, content_type)`` for the ``/metrics`` endpoint."""
    if not _PROM:
        return b"", "text/plain; charset=utf-8"
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def _safe(fn):  # metrics must never break a request
    def wrapper(*args: Any, **kwargs: Any) -> None:
        if not _PROM:
            return None
        try:
            fn(*args, **kwargs)
        except Exception:  # pragma: no cover
            log.debug("metric update failed", exc_info=True)
        return None

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


@_safe
def observe_request(route: str, status: int | str, seconds: float) -> None:
    """HTTP request; ``route`` must be the route *template* (``/v1/documents/{id}``)."""
    _HTTP_TOTAL.labels(route, str(status)).inc()
    _HTTP_SECONDS.labels(route).observe(max(seconds, 0.0))


@_safe
def observe_chat(
    answered: bool,
    seconds: float,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    model: str | None = None,
) -> None:
    label = "true" if answered else "false"
    _CHAT_TOTAL.labels(label).inc()
    _CHAT_SECONDS.labels(label).observe(max(seconds, 0.0))
    name = model or "unknown"
    if tokens_in:
        _TOKENS.labels(name, "input").inc(tokens_in)
    if tokens_out:
        _TOKENS.labels(name, "output").inc(tokens_out)
    cost = estimate_cost(model, tokens_in, tokens_out)
    if cost > 0:
        _COST.labels(name).inc(cost)


@_safe
def observe_ingestion(connector: str, outcome: str, count: int = 1) -> None:
    _INGEST.labels(connector, outcome).inc(count)
    if outcome in {"upserted", "unchanged", "deleted"}:
        _FRESHNESS.labels(connector).set(time.time())


@_safe
def observe_stage(stage: str, seconds: float) -> None:
    _STAGE.labels(stage).observe(max(seconds, 0.0))


@_safe
def observe_llm_error(model: str | None, kind: str = "error") -> None:
    _LLM_ERRORS.labels(model or "unknown", kind).inc()


@_safe
def observe_feedback(score: int, kind: str = "rating") -> None:
    """``score`` in {-1, 0, 1}; ``kind``: rating | obsolete_source | wrong_source."""
    label = "negative" if score < 0 else "positive" if score > 0 else "neutral"
    _FEEDBACK.labels(label, kind).inc()


@_safe
def observe_guardrail(guardrail: str, action: str) -> None:
    """``action``: blocked | redacted | allowed."""
    _GUARDRAIL.labels(guardrail, action).inc()


@_safe
def set_index_freshness(connector: str, timestamp: float | None = None) -> None:
    _FRESHNESS.labels(connector).set(timestamp if timestamp is not None else time.time())


@_safe
def observe_eval(metrics: Mapping[str, float]) -> None:
    """Expose the latest offline evaluation scores (quality-drift alerts)."""
    for name, value in metrics.items():
        _EVAL.labels(name).set(float(value))
