"""Langfuse tracer (SDK v2): one trace per request, nested spans and LLM generations.

Mapping: root span -> ``trace``; child span -> ``span``; span carrying ``model`` /
``tokens_in`` / ``tokens_out`` (or named ``llm``/``generation``) -> ``generation`` with usage;
``Span.event`` -> Langfuse ``event``. See ``_base`` for the attribute conventions.

Observations are created when the span *ends*, with explicit ids and timestamps, so the
exporter needs no live handle on the parent. The SDK batches and sends from a background
thread: if Langfuse is down, requests are never blocked or failed (errors are logged once
per failure burst). Without credentials the tracer disables itself.

Options (env fallback): ``public_key`` (LANGFUSE_PUBLIC_KEY), ``secret_key``
(LANGFUSE_SECRET_KEY), ``host`` (LANGFUSE_HOST), ``sample_rate`` (0..1, per trace),
``release``, ``environment``, ``flush_at``, ``flush_interval``, ``timeout``, ``enabled``,
``client`` (pre-built client, mainly for tests).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.observability.tracers._base import (
    INPUT_KEYS,
    OUTPUT_KEYS,
    SESSION_KEYS,
    SpanState,
    StateTracer,
)

log = get_logger(__name__)


@register("tracer", "langfuse")
class LangfuseTracer(StateTracer):
    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        sample_rate: float = 1.0,
        release: str | None = None,
        environment: str | None = None,
        flush_at: int | None = None,
        flush_interval: float | None = None,
        timeout: int | None = 5,
        enabled: bool = True,
        client: Any = None,
    ):
        super().__init__(sample_rate)
        self.client: Any = client
        if client is None and enabled:
            public_key = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY") or None
            secret_key = secret_key or os.environ.get("LANGFUSE_SECRET_KEY") or None
            host = host or os.environ.get("LANGFUSE_HOST") or None
            if not (public_key and secret_key):
                log.warning("Langfuse keys are not set; the langfuse tracer is disabled")
            else:
                module = optional_import("langfuse", "observability")
                try:
                    self.client = module.Langfuse(
                        public_key=public_key,
                        secret_key=secret_key,
                        host=host,
                        release=release,
                        environment=environment,
                        flush_at=flush_at,
                        flush_interval=flush_interval,
                        timeout=timeout,
                    )
                except Exception:
                    log.warning("Cannot initialise Langfuse; tracing disabled", exc_info=True)

    async def healthcheck(self) -> bool:
        # Observability must never make the service "unready": only report disabled state.
        return True

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def export(self, state: SpanState) -> None:
        if self.client is None:
            return
        common: dict[str, Any] = {
            "id": state.span_id,
            "trace_id": state.trace_id,
            "parent_observation_id": state.parent_id,
            "name": state.name,
            "start_time": state.start,
            "end_time": state.end,
            "input": state.first(INPUT_KEYS),
            "output": state.first(OUTPUT_KEYS),
            "metadata": state.metadata() or None,
        }
        if state.error:
            common["level"] = "ERROR"
            common["status_message"] = state.error
        if state.is_root:
            self.client.trace(
                id=state.trace_id,
                name=state.name,
                timestamp=state.start,
                user_id=state.attributes.get("user_id"),
                session_id=state.first(SESSION_KEYS),
                input=common["input"],
                output=common["output"],
                metadata=common["metadata"],
            )
            common["parent_observation_id"] = None
        if state.is_generation:
            usage = {
                "input": state.attributes.get("tokens_in"),
                "output": state.attributes.get("tokens_out"),
                "unit": "TOKENS",
            }
            self.client.generation(
                **common,
                model=state.attributes.get("model"),
                usage={k: v for k, v in usage.items() if v is not None} or None,
            )
        else:
            self.client.span(**common)
        for name, attrs, ts in state.events:
            self.client.event(
                trace_id=state.trace_id,
                parent_observation_id=state.span_id,
                name=name,
                start_time=ts,
                metadata=attrs or None,
            )

    async def aclose(self) -> None:
        if self.client is None:
            return
        client, self.client = self.client, None

        def _flush() -> None:
            try:
                client.flush()
                client.shutdown()
            except Exception:
                log.warning("Langfuse flush failed", exc_info=True)

        await asyncio.to_thread(_flush)
