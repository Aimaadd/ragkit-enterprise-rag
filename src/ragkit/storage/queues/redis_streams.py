"""Redis Streams message queue (consumer groups, at-least-once)."""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from collections.abc import AsyncIterator
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.interfaces import MessageQueue
from ragkit.core.models import QueueMessage
from ragkit.core.registry import register
from ragkit.storage.errors import StorageError

log = logging.getLogger(__name__)

DEFAULT_GROUP = "ragkit"


@register("queue", "redis_streams")
class RedisStreamsQueue(MessageQueue):
    """One stream per topic (``<stream_prefix><topic>``), one consumer group per ``group``.

    Options: ``url``, ``stream_prefix`` (``ragkit:``), ``claim_idle_ms`` (messages delivered but
    not acked for that long are claimed by a live consumer, default 60000), ``maxlen``
    (approximate stream trimming, default 100000, ``None`` = unbounded; trimming can drop
    messages nobody consumed yet), ``consumer`` (name, default ``hostname-pid``), ``block_ms``
    and ``batch_size``.

    ``ack`` XACKs; ``nack(requeue=True)`` appends a copy with ``attempts + 1`` then XACKs the
    original. Entries are not XDELed (other groups may still need them); trimming reclaims them.
    """

    def __init__(
        self,
        url: str = "redis://localhost:6379/0",
        stream_prefix: str = "ragkit:",
        claim_idle_ms: int = 60_000,
        maxlen: int | None = 100_000,
        consumer: str | None = None,
        block_ms: int = 1000,
        batch_size: int = 10,
    ):
        self._url = url
        self._prefix = stream_prefix
        self._claim_idle_ms = claim_idle_ms
        self._maxlen = maxlen
        self._consumer = consumer or f"{socket.gethostname()}-{os.getpid()}"
        self._block_ms = block_ms
        self._batch_size = batch_size
        self._redis: Any = None
        self._groups: dict[tuple[str, str], str] = {}

    async def startup(self) -> None:
        if self._redis is None:
            aioredis = optional_import("redis.asyncio", "redis")
            self._redis = aioredis.from_url(self._url, decode_responses=True)

    async def aclose(self) -> None:
        client, self._redis = self._redis, None
        if client is not None:
            await client.aclose()

    async def healthcheck(self) -> bool:
        return bool(await self._client().ping())

    def _client(self) -> Any:
        if self._redis is None:
            raise StorageError("RedisStreamsQueue is not started (call startup() first)")
        return self._redis

    def _key(self, topic: str) -> str:
        return f"{self._prefix}{topic}"

    async def _add(self, topic: str, payload: dict[str, Any], attempts: int) -> None:
        await self._client().xadd(
            self._key(topic),
            {"payload": json.dumps(payload), "attempts": attempts},
            maxlen=self._maxlen,
            approximate=self._maxlen is not None,
        )

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        await self._add(topic, payload, 1)

    async def _ensure_group(self, key: str, group: str) -> None:
        errors = optional_import("redis.exceptions", "redis")
        try:
            await self._client().xgroup_create(key, group, id="0", mkstream=True)
        except errors.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def _decode(
        self, topic: str, group: str, entry_id: str, fields: dict[str, str], extra_attempts: int
    ) -> QueueMessage | None:
        try:
            payload = json.loads(fields["payload"])
            attempts = int(fields.get("attempts", 1)) + extra_attempts
        except (KeyError, TypeError, ValueError):
            log.error("Dropping malformed message %s on topic %s", entry_id, topic)
            return None
        self._groups[(topic, entry_id)] = group
        return QueueMessage(id=entry_id, topic=topic, payload=payload, attempts=attempts)

    async def _claim_stuck(self, topic: str, group: str) -> list[QueueMessage]:
        client, key = self._client(), self._key(topic)
        result = await client.xautoclaim(
            key,
            group,
            self._consumer,
            min_idle_time=self._claim_idle_ms,
            start_id="0-0",
            count=self._batch_size,
        )
        out: list[QueueMessage] = []
        for entry_id, fields in result[1]:
            message = None
            if fields:
                pending = await client.xpending_range(
                    key, group, min=entry_id, max=entry_id, count=1
                )
                delivered = pending[0]["times_delivered"] if pending else 2
                message = self._decode(topic, group, entry_id, fields, max(delivered - 1, 1))
            if message is None:
                await client.xack(key, group, entry_id)
            else:
                out.append(message)
        return out

    async def consume(self, topic: str, group: str = DEFAULT_GROUP) -> AsyncIterator[QueueMessage]:
        client, key = self._client(), self._key(topic)
        await self._ensure_group(key, group)
        claim_every = max(self._claim_idle_ms / 1000 / 2, 0.5)
        last_claim = float("-inf")
        while True:
            batch: list[QueueMessage] = []
            if time.monotonic() - last_claim >= claim_every:
                last_claim = time.monotonic()
                batch = await self._claim_stuck(topic, group)
            if not batch:
                response = await client.xreadgroup(
                    group,
                    self._consumer,
                    {key: ">"},
                    count=self._batch_size,
                    block=self._block_ms,
                )
                for _, entries in response or []:
                    for entry_id, fields in entries:
                        message = self._decode(topic, group, entry_id, fields or {}, 0)
                        if message is None:
                            await client.xack(key, group, entry_id)
                        else:
                            batch.append(message)
            for message in batch:
                yield message

    async def ack(self, message: QueueMessage) -> None:
        group = self._groups.pop((message.topic, message.id), DEFAULT_GROUP)
        await self._client().xack(self._key(message.topic), group, message.id)

    async def nack(self, message: QueueMessage, requeue: bool = True) -> None:
        if requeue:
            await self._add(message.topic, message.payload, message.attempts + 1)
        await self.ack(message)
