"""Fan-out tracer: every span is mirrored to several child tracers.

Options: ``tracers``: list of ``{type, options}`` (same shape as any component config), e.g.::

    tracer:
      type: composite
      options:
        tracers:
          - { type: langfuse }
          - { type: logging, options: { level: DEBUG } }

Span-derived Prometheus metrics are emitted once by the composite itself, not by each child. A failing child never affects the others nor the request. Children are built through the
plugin registry; instances can also be passed directly (tests).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from ragkit.core import registry
from ragkit.core.config import ComponentConfig
from ragkit.core.interfaces import Span, Tracer
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.observability.tracers.metrics import MetricsTracer

log = get_logger(__name__)


class _FanOutSpan(Span):
    def __init__(self, spans: list[Span]):
        self._spans = spans

    def set(self, **attributes: Any) -> None:
        for s in self._spans:
            try:
                s.set(**attributes)
            except Exception:
                log.debug("child span set failed", exc_info=True)

    def event(self, name: str, **attributes: Any) -> None:
        for s in self._spans:
            try:
                s.event(name, **attributes)
            except Exception:
                log.debug("child span event failed", exc_info=True)


@register("tracer", "composite")
class CompositeTracer(Tracer):
    def __init__(self, tracers: list[dict[str, Any] | Tracer] | None = None):
        self._metrics = MetricsTracer()
        self.tracers: list[Tracer] = []
        for item in tracers or []:
            if isinstance(item, Tracer):
                child = item
            else:
                config = ComponentConfig.model_validate(item)
                if config.type == "composite":
                    raise ValueError("composite tracers cannot be nested")
                child = registry.create("tracer", config)
            if hasattr(child, "emit_metrics"):
                child.emit_metrics = False
            self.tracers.append(child)

    @asynccontextmanager
    async def span(self, name: str, **attributes: Any) -> AsyncIterator[Span]:
        async with AsyncExitStack() as stack:
            spans: list[Span] = []
            for tracer in (self._metrics, *self.tracers):
                try:
                    spans.append(await stack.enter_async_context(tracer.span(name, **attributes)))
                except Exception:
                    log.warning("Tracer %s failed to open span", type(tracer).__name__, exc_info=True)
            yield _FanOutSpan(spans)

    async def startup(self) -> None:
        for t in self.tracers:
            await t.startup()

    async def aclose(self) -> None:
        for t in self.tracers:
            try:
                await t.aclose()
            except Exception:
                log.warning("Tracer %s failed to close", type(t).__name__, exc_info=True)

    async def healthcheck(self) -> bool:
        return True
