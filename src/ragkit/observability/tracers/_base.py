"""Shared plumbing for tracers that export finished spans (logging, langfuse).

Attribute conventions understood by the exporters (set by the API/generation code):

* ``input`` / ``question`` / ``prompt`` -> span input;  ``output`` / ``answer`` -> span output
* ``user_id``, ``session_id`` (or ``conversation_id``) -> trace identity (root span only)
* ``model``, ``tokens_in``, ``tokens_out`` on a child span (or a child named ``llm*`` /
  ``generation*``) -> marks the span as an LLM *generation*
* anything else -> metadata
"""

from __future__ import annotations

import contextvars
import random
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from ragkit.core.interfaces import Span, Tracer
from ragkit.core.observability import get_logger
from ragkit.observability.redact import redact
from ragkit.observability.span_metrics import observe_span

log = get_logger(__name__)

INPUT_KEYS = ("input", "question", "prompt")
OUTPUT_KEYS = ("output", "answer")
SESSION_KEYS = ("session_id", "conversation_id")
_RESERVED = {*INPUT_KEYS, *OUTPUT_KEYS, *SESSION_KEYS, "user_id", "model", "tokens_in",
             "tokens_out", "error"}


@dataclass
class SpanState:
    """Mutable record of one span, exported when it ends."""

    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[tuple[str, dict[str, Any], datetime]] = field(default_factory=list)
    start: datetime = field(default_factory=lambda: datetime.now(UTC))
    end: datetime | None = None
    duration_ms: float = 0.0
    error: str | None = None
    sampled: bool = True

    @property
    def is_root(self) -> bool:
        return self.parent_id is None

    @property
    def is_generation(self) -> bool:
        """LLM call: a child span named ``llm*``/``generation*`` or carrying model/token usage.
        The root span (which may also report ``model``) stays a plain span."""
        if self.is_root:
            return False
        a = self.attributes
        return (
            self.name.startswith(("llm", "generation"))
            or "model" in a
            or "tokens_in" in a
            or "tokens_out" in a
        )

    def first(self, keys: tuple[str, ...]) -> Any:
        return next((self.attributes[k] for k in keys if self.attributes.get(k) is not None), None)

    def metadata(self) -> dict[str, Any]:
        return {k: v for k, v in self.attributes.items() if k not in _RESERVED}


class StateSpan(Span):
    """``Span`` facade over a ``SpanState``. Never raises."""

    def __init__(self, state: SpanState):
        self.state = state

    def set(self, **attributes: Any) -> None:
        self.state.attributes.update(redact(attributes))

    def event(self, name: str, **attributes: Any) -> None:
        self.state.events.append((name, redact(attributes), datetime.now(UTC)))


class StateTracer(Tracer):
    """Tracer base: builds nested ``SpanState`` objects (via contextvars) and calls ``export``.

    Subclasses implement ``export(state)``; exceptions raised there are swallowed and logged
    so that an observability outage never fails a user request. Sampling (``sample_rate``,
    decided per trace at the root span) only gates ``export``: Prometheus metrics derived from
    the spans (``emit_metrics``, see ``span_metrics``) always see every span.
    """

    #: feed ``span_metrics.observe_span`` on every span end (``composite`` turns it off for
    #: its children and emits once itself)
    emit_metrics: bool = True

    def __init__(self, sample_rate: float = 1.0):
        self.sample_rate = min(max(float(sample_rate), 0.0), 1.0)
        # One context per tracer instance, so tracers fanned out by `composite` do not nest
        # inside each other.
        self._current: contextvars.ContextVar[SpanState | None] = contextvars.ContextVar(
            f"ragkit_current_span_{id(self)}", default=None
        )

    def export(self, state: SpanState) -> None:  # pragma: no cover - abstract-ish
        raise NotImplementedError

    @asynccontextmanager
    async def span(self, name: str, **attributes: Any) -> AsyncIterator[Span]:
        parent = self._current.get()
        sampled = parent.sampled if parent else random.random() < self.sample_rate
        state = SpanState(
            name=name,
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent.span_id if parent else None,
            attributes=redact(attributes) if sampled else dict(attributes),
            sampled=sampled,
        )
        token = self._current.set(state)
        started = time.perf_counter()
        try:
            yield StateSpan(state)
        except BaseException as exc:
            state.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                self._current.reset(token)
            except ValueError:
                # Streaming async generators resume in another Context (e.g. Starlette's
                # StreamingResponse), where the token is invalid: restore the parent instead.
                self._current.set(parent)
            state.duration_ms = (time.perf_counter() - started) * 1000
            state.end = datetime.now(UTC)
            if self.emit_metrics:
                observe_span(state.name, state.duration_ms / 1000, state.attributes, state.error)
            if sampled:
                try:
                    self.export(state)
                except Exception:
                    log.warning("Tracer %s failed to export span %s", type(self).__name__, name,
                                exc_info=True)
