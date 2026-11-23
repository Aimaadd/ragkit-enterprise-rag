"""Kafka / Redpanda message queue (aiokafka, manual commits)."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.interfaces import MessageQueue
from ragkit.core.models import QueueMessage
from ragkit.core.registry import register
from ragkit.storage.errors import StorageError

log = logging.getLogger(__name__)


@dataclass
class _ConsumerState:
    consumer: Any
    inflight: dict[Any, set[int]] = field(default_factory=lambda: defaultdict(set))
    highest: dict[Any, int] = field(default_factory=dict)
    committed: dict[Any, int] = field(default_factory=dict)


@register("queue", "kafka")
class KafkaQueue(MessageQueue):
    """One Kafka topic per queue topic (``<topic_prefix><topic>``), consumer ``group`` = group id.

    Options: ``bootstrap_servers`` (``localhost:9092``), ``topic_prefix`` (``ragkit.``). The
    broker must allow topic auto-creation (or topics must exist). Consumers start from the
    earliest offset. Offsets are committed manually on ``ack``: the committed offset only moves
    past a message once every earlier message of its partition has been acked or nacked, so a
    crash redelivers unacked messages. ``nack(requeue=True)`` republishes the payload with
    ``attempts + 1`` (in a header) and then completes the original.
    """

    def __init__(self, bootstrap_servers: str = "localhost:9092", topic_prefix: str = "ragkit."):
        self._bootstrap = bootstrap_servers
        self._prefix = topic_prefix
        self._producer: Any = None
        self._inflight: dict[tuple[str, str], _ConsumerState] = {}

    async def startup(self) -> None:
        if self._producer is None:
            aiokafka = optional_import("aiokafka", "kafka")
            producer = aiokafka.AIOKafkaProducer(bootstrap_servers=self._bootstrap)
            await producer.start()
            self._producer = producer

    async def aclose(self) -> None:
        producer, self._producer = self._producer, None
        if producer is not None:
            await producer.stop()

    async def healthcheck(self) -> bool:
        return self._producer is not None

    def _topic(self, topic: str) -> str:
        return f"{self._prefix}{topic}"

    async def _send(self, topic: str, payload: dict[str, Any], attempts: int) -> None:
        if self._producer is None:
            raise StorageError("KafkaQueue is not started (call startup() first)")
        await self._producer.send_and_wait(
            self._topic(topic),
            json.dumps(payload).encode(),
            headers=[("attempts", str(attempts).encode())],
        )

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        await self._send(topic, payload, 1)

    async def consume(self, topic: str, group: str = "ragkit") -> AsyncIterator[QueueMessage]:
        aiokafka = optional_import("aiokafka", "kafka")
        consumer = aiokafka.AIOKafkaConsumer(
            self._topic(topic),
            bootstrap_servers=self._bootstrap,
            group_id=group,
            enable_auto_commit=False,
            auto_offset_reset="earliest",
        )
        await consumer.start()
        state = _ConsumerState(consumer)
        mine: set[tuple[str, str]] = set()
        try:
            async for record in consumer:
                tp = aiokafka.TopicPartition(record.topic, record.partition)
                try:
                    payload = json.loads(record.value)
                    headers = dict(record.headers or [])
                    attempts = int(headers.get("attempts", b"1"))
                except (TypeError, ValueError):
                    log.error("Skipping malformed record %s on topic %s", record.offset, topic)
                    state.inflight[tp].add(record.offset)
                    state.highest[tp] = record.offset
                    await self._complete(state, tp, record.offset)
                    continue
                state.inflight[tp].add(record.offset)
                state.highest[tp] = record.offset
                message = QueueMessage(
                    id=f"{record.partition}:{record.offset}",
                    topic=topic,
                    payload=payload,
                    attempts=attempts,
                )
                key = (topic, message.id)
                self._inflight[key] = state
                mine.add(key)
                yield message
        finally:
            for key in mine:
                self._inflight.pop(key, None)
            await consumer.stop()

    async def _complete(self, state: _ConsumerState, tp: Any, offset: int) -> None:
        inflight = state.inflight[tp]
        inflight.discard(offset)
        commit_to = min(inflight) if inflight else state.highest[tp] + 1
        if commit_to > state.committed.get(tp, -1):
            try:
                await state.consumer.commit({tp: commit_to})
                state.committed[tp] = commit_to
            except Exception:
                log.exception("Kafka commit failed for %s (message will be redelivered)", tp)

    async def ack(self, message: QueueMessage) -> None:
        state = self._inflight.pop((message.topic, message.id), None)
        if state is None:
            return
        aiokafka = optional_import("aiokafka", "kafka")
        partition, offset = (int(x) for x in message.id.split(":"))
        tp = aiokafka.TopicPartition(self._topic(message.topic), partition)
        await self._complete(state, tp, offset)

    async def nack(self, message: QueueMessage, requeue: bool = True) -> None:
        if requeue:
            await self._send(message.topic, message.payload, message.attempts + 1)
        await self.ack(message)
