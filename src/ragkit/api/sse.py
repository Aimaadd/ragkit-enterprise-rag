"""Server-Sent Events helpers: framing, heartbeats, disconnect handling."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from pydantic_core import to_jsonable_python
from starlette.requests import Request

from ragkit.api import _compat
from ragkit.core.errors import AccessDeniedError
from ragkit.core.models import ChatStreamEvent
from ragkit.core.observability import get_logger

log = get_logger(__name__)

HEARTBEAT_SECONDS = 15.0
HEARTBEAT_FRAME = ": keepalive\n\n"


def format_event(event: str, data: Any) -> str:
    payload = json.dumps(to_jsonable_python(data, fallback=str), ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


async def sse_stream(
    request: Request,
    events: AsyncIterator[ChatStreamEvent],
    *,
    first: ChatStreamEvent | None = None,
    heartbeat: float | None = None,
) -> AsyncIterator[str]:
    """Yield SSE frames from RAGService events; stops promptly when the client leaves.

    ``first`` is an already-consumed event (used to surface access errors as HTTP 403
    before the response starts). Metrics are reported once the stream ends.
    """
    interval = heartbeat if heartbeat is not None else HEARTBEAT_SECONDS
    started = time.perf_counter()
    done_data: dict[str, Any] = {}
    saw_done = False
    failed = False

    def track(event: ChatStreamEvent) -> None:
        nonlocal saw_done, failed, done_data
        if event.event == "done":
            saw_done = True
            data = event.data
            if hasattr(data, "model_dump"):
                data = data.model_dump(mode="json")
            if isinstance(data, dict):
                done_data = data
        elif event.event == "error":
            failed = True

    pending: asyncio.Task[ChatStreamEvent] | None = None
    try:
        if first is not None:
            track(first)
            yield format_event(first.event, first.data)
        it = events.__aiter__()
        while True:
            pending = asyncio.ensure_future(it.__anext__())
            while True:
                finished, _ = await asyncio.wait({pending}, timeout=interval)
                if finished:
                    break
                if await request.is_disconnected():
                    return
                yield HEARTBEAT_FRAME
            try:
                event = pending.result()
            except StopAsyncIteration:
                pending = None
                break
            pending = None
            track(event)
            yield format_event(event.event, event.data)
    except AccessDeniedError:
        failed = True
        yield format_event("error", {"message": "Accès refusé."})
    except asyncio.CancelledError:
        raise
    except Exception:
        failed = True
        log.exception("Chat stream failed")
        yield format_event("error", {"message": "Une erreur est survenue, veuillez réessayer."})
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        aclose = getattr(events, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                log.debug("stream aclose failed", exc_info=True)
        if saw_done and not failed:
            _compat.observe_chat(
                bool(done_data.get("answered", True)),
                time.perf_counter() - started,
                done_data.get("tokens_in"),
                done_data.get("tokens_out"),
                done_data.get("model"),
            )
