"""In-process message queue (demo / tests)."""

from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any

from ragkit.core.interfaces import MessageQueue
from ragkit.core.models import QueueMessage
from ragkit.core.registry import register


@register("queue", "memory")
class MemoryQueue(MessageQueue):
    """asyncio queues per ``(topic, group)`` with at-least-once delivery.

    Every consumer group receives its own copy of each message (competing consumers share one
    group). Messages published before the first group subscribes to a topic are kept and handed
    to that first group; groups created later only see newer messages. A message that is
    delivered but neither acked nor nacked is redelivered when its consumer stops iterating.
    """

    def __init__(self) -> None:
        self._groups: dict[str, dict[str, asyncio.Queue[QueueMessage]]] = defaultdict(dict)
        self._backlog: dict[str, list[QueueMessage]] = defaultdict(list)
        self._inflight: dict[str, tuple[asyncio.Queue[QueueMessage], QueueMessage]] = {}

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        groups = self._groups[topic]
        if not groups:
            self._backlog[topic].append(
                QueueMessage(id=uuid.uuid4().hex, topic=topic, payload=payload)
            )
            return
        for queue in groups.values():
            queue.put_nowait(QueueMessage(id=uuid.uuid4().hex, topic=topic, payload=payload))

    def _queue(self, topic: str, group: str) -> asyncio.Queue[QueueMessage]:
        groups = self._groups[topic]
        if group not in groups:
            queue: asyncio.Queue[QueueMessage] = asyncio.Queue()
            for message in self._backlog.pop(topic, []):
                queue.put_nowait(message)
            groups[group] = queue
        return groups[group]

    async def consume(self, topic: str, group: str = "ragkit") -> AsyncIterator[QueueMessage]:
        queue = self._queue(topic, group)
        mine: set[str] = set()
        try:
            while True:
                message = await queue.get()
                self._inflight[message.id] = (queue, message)
                mine.add(message.id)
                yield message
        finally:
            for message_id in mine:
                entry = self._inflight.pop(message_id, None)
                if entry is not None:
                    entry[0].put_nowait(
                        entry[1].model_copy(update={"attempts": entry[1].attempts + 1})
                    )

    async def ack(self, message: QueueMessage) -> None:
        self._inflight.pop(message.id, None)

    async def nack(self, message: QueueMessage, requeue: bool = True) -> None:
        entry = self._inflight.pop(message.id, None)
        if requeue and entry is not None:
            queue, original = entry
            queue.put_nowait(original.model_copy(update={"attempts": original.attempts + 1}))
