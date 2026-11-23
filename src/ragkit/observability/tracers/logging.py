"""Tracer that writes one structured log line per finished span (with its duration)."""

from __future__ import annotations

import logging
from typing import Any

from ragkit.core.registry import register
from ragkit.observability.tracers._base import SpanState, StateTracer


@register("tracer", "logging")
class LoggingTracer(StateTracer):
    """Logs ``span <name> <duration>ms`` on logger ``ragkit.trace`` with structured extras.

    Options: ``level`` (default INFO), ``logger`` (name), ``max_attr_chars`` (truncate long
    values such as prompts), ``include_attributes`` (False keeps only timings), ``sample_rate``.
    Combine with ``observability.log_json: true`` to get machine-readable lines.
    """

    def __init__(
        self,
        level: str = "INFO",
        logger: str = "ragkit.trace",
        max_attr_chars: int = 500,
        include_attributes: bool = True,
        sample_rate: float = 1.0,
    ):
        super().__init__(sample_rate)
        self.level = getattr(logging, str(level).upper(), logging.INFO)
        self.logger = logging.getLogger(logger)
        self.max_attr_chars = max_attr_chars
        self.include_attributes = include_attributes

    def _trim(self, value: Any) -> Any:
        if isinstance(value, str) and len(value) > self.max_attr_chars:
            return value[: self.max_attr_chars] + "…"
        if isinstance(value, dict | list | tuple):
            text = str(value)
            return text if len(text) <= self.max_attr_chars else text[: self.max_attr_chars] + "…"
        return value

    def export(self, state: SpanState) -> None:
        if not self.logger.isEnabledFor(self.level):
            return
        extra: dict[str, Any] = {
            "span": state.name,
            "trace_id": state.trace_id,
            "span_id": state.span_id,
            "parent_id": state.parent_id,
            "duration_ms": round(state.duration_ms, 2),
            "status": "error" if state.error else "ok",
        }
        if state.error:
            extra["error"] = state.error
        if self.include_attributes:
            extra["attributes"] = {k: self._trim(v) for k, v in state.attributes.items()}
        if state.events:
            extra["events"] = [name for name, _, _ in state.events]
        level = logging.ERROR if state.error else self.level
        self.logger.log(level, "span %s %.1fms", state.name, state.duration_ms, extra=extra)
