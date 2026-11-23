"""Queue consumer: reads ``ConnectorEvent`` messages and runs them through the pipeline."""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING

from ragkit.core.models import QueueMessage
from ragkit.core.observability import get_logger
from ragkit.ingestion.pipeline import DEAD_LETTER_TOPIC, IngestionPipeline, event_from_payload

if TYPE_CHECKING:
    from ragkit.app.container import Services

log = get_logger(__name__)


async def run_worker(
    services: Services,
    pipeline: IngestionPipeline,
    *,
    topic: str = "documents",
    stop_event: asyncio.Event | None = None,
    group: str = "ragkit",
    concurrency: int | None = None,
) -> None:
    """Consume ``topic`` until ``stop_event`` is set (or the queue iterator ends).

    * a processed message is acked (pipeline failures are already dead-lettered by the pipeline);
    * a malformed message goes straight to the ``dead-letter`` topic and is acked;
    * an unexpected error nacks (requeue) until ``settings.ingestion.max_attempts`` deliveries.
    """
    stop = stop_event or asyncio.Event()
    queue = services.queue
    max_attempts = max(services.settings.ingestion.max_attempts, 1)
    limit = asyncio.Semaphore(max(concurrency or services.settings.ingestion.concurrency, 1))
    tasks: set[asyncio.Task[None]] = set()

    async def handle(msg: QueueMessage) -> None:
        try:
            try:
                event = event_from_payload(msg.payload)
            except Exception as exc:
                log.error("malformed message %s: %s", msg.id, exc)
                await queue.publish(
                    DEAD_LETTER_TOPIC, {"payload": msg.payload, "error": f"malformed: {exc}", "stage": "fetch"}
                )
                await queue.ack(msg)
                return
            try:
                outcome = await pipeline.process_event(event)
                log.debug("message %s -> %s", msg.id, outcome)
                await queue.ack(msg)
            except Exception:
                log.exception("worker error on message %s", msg.id)
                give_up = msg.attempts >= max_attempts
                if give_up:
                    await queue.publish(
                        DEAD_LETTER_TOPIC, {**msg.payload, "error": "worker error", "stage": "upsert"}
                    )
                await queue.nack(msg, requeue=not give_up)
        finally:
            limit.release()

    iterator = queue.consume(topic, group).__aiter__()
    stop_waiter = asyncio.ensure_future(stop.wait())
    try:
        while not stop.is_set():
            nxt = asyncio.ensure_future(iterator.__anext__())
            done, _ = await asyncio.wait({nxt, stop_waiter}, return_when=asyncio.FIRST_COMPLETED)
            if nxt not in done:
                nxt.cancel()
                with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
                    await nxt
                break
            try:
                msg = nxt.result()
            except StopAsyncIteration:
                break
            await limit.acquire()
            task = asyncio.create_task(handle(msg))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    finally:
        stop_waiter.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()
