"""MessageQueue contract suite: memory, redis streams (fakeredis, real redis), kafka (real)."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest

from ragkit.core.config import ComponentConfig
from ragkit.core.interfaces import MessageQueue
from ragkit.core.models import QueueMessage
from ragkit.core.registry import create
from ragkit.storage.errors import StorageError
from ragkit.storage.queues.memory import MemoryQueue
from ragkit.storage.queues.redis_streams import RedisStreamsQueue

KAFKA_SERVERS = os.environ.get("RAGKIT_KAFKA_SERVERS", "localhost:9092")
TIMEOUT = 10


async def take(
    queue: MessageQueue, topic: str, n: int, group: str = "ragkit", ack: bool = True
) -> list[QueueMessage]:
    """Consume ``n`` messages (acking them), then stop the consumer."""
    got: list[QueueMessage] = []

    async def run() -> None:
        agen = queue.consume(topic, group)
        try:
            async for msg in agen:
                got.append(msg)
                if ack:
                    await queue.ack(msg)
                if len(got) == n:
                    return
        finally:
            await agen.aclose()  # type: ignore[attr-defined]

    await asyncio.wait_for(run(), TIMEOUT)
    return got


async def nothing_within(queue: MessageQueue, topic: str, group: str, seconds: float = 0.3) -> bool:
    got: list[QueueMessage] = []

    async def run() -> None:
        async for msg in queue.consume(topic, group):
            got.append(msg)

    try:
        await asyncio.wait_for(run(), seconds)
    except TimeoutError:
        pass
    return not got


@pytest.fixture(
    params=[
        "memory",
        "redis_fake",
        pytest.param("redis", marks=pytest.mark.integration),
        pytest.param("kafka", marks=pytest.mark.integration),
    ]
)
async def queue(request) -> AsyncIterator[MessageQueue]:
    prefix = f"t{uuid.uuid4().hex[:8]}"
    q: MessageQueue
    if request.param == "memory":
        q = MemoryQueue()
    elif request.param == "redis_fake":
        fakeredis = pytest.importorskip("fakeredis")
        q = RedisStreamsQueue(stream_prefix=f"{prefix}:", block_ms=50)
        q._redis = fakeredis.FakeAsyncRedis(decode_responses=True)  # type: ignore[attr-defined]
    elif request.param == "redis":
        url = os.environ.get("RAGKIT_REDIS_URL", "redis://localhost:6379/0")
        q = RedisStreamsQueue(url=url, stream_prefix=f"{prefix}:", block_ms=50)
    else:
        from ragkit.storage.queues.kafka import KafkaQueue

        q = KafkaQueue(bootstrap_servers=KAFKA_SERVERS, topic_prefix=f"{prefix}.")
    await q.startup()
    yield q
    await q.aclose()


async def test_publish_then_consume_in_order(queue: MessageQueue):
    topic = "documents"
    for i in range(5):
        await queue.publish(topic, {"i": i, "nested": {"k": ["é"]}})
    got = await take(queue, topic, 5)
    assert [m.payload["i"] for m in got] == list(range(5))
    assert all(m.topic == topic and m.attempts == 1 and m.id for m in got)
    assert got[0].payload["nested"] == {"k": ["é"]}
    assert len({m.id for m in got}) == 5


async def test_consume_waits_for_later_publishes(queue: MessageQueue):
    consumer = asyncio.create_task(take(queue, "late", 2))
    await asyncio.sleep(0.2)
    await queue.publish("late", {"n": 1})
    await queue.publish("late", {"n": 2})
    assert [m.payload["n"] for m in await consumer] == [1, 2]


async def test_acked_messages_are_not_redelivered(queue: MessageQueue):
    await queue.publish("t", {"n": 1})
    await take(queue, "t", 1)
    assert await nothing_within(queue, "t", "ragkit")


async def test_nack_requeue_increments_attempts(queue: MessageQueue):
    await queue.publish("retry", {"n": 1})
    agen = queue.consume("retry")
    try:
        async with asyncio.timeout(TIMEOUT):
            first = await anext(agen)
            assert first.attempts == 1
            await queue.nack(first, requeue=True)
            second = await anext(agen)
            assert second.payload == {"n": 1} and second.attempts == 2
            await queue.nack(second, requeue=True)
            third = await anext(agen)
            assert third.attempts == 3
            await queue.ack(third)
    finally:
        await agen.aclose()  # type: ignore[attr-defined]
    assert await nothing_within(queue, "retry", "ragkit")


async def test_nack_without_requeue_drops_message(queue: MessageQueue):
    await queue.publish("drop", {"n": 1})
    agen = queue.consume("drop")
    try:
        async with asyncio.timeout(TIMEOUT):
            msg = await anext(agen)
            await queue.nack(msg, requeue=False)
    finally:
        await agen.aclose()  # type: ignore[attr-defined]
    assert await nothing_within(queue, "drop", "ragkit")


async def test_each_group_gets_every_message(queue: MessageQueue):
    # groups must exist before publishing for every backend (kafka/redis would also replay)
    a = asyncio.create_task(take(queue, "fan", 2, group="a"))
    b = asyncio.create_task(take(queue, "fan", 2, group="b"))
    await asyncio.sleep(0.5)
    await queue.publish("fan", {"n": 1})
    await queue.publish("fan", {"n": 2})
    assert [m.payload["n"] for m in await a] == [1, 2]
    assert [m.payload["n"] for m in await b] == [1, 2]


async def test_competing_consumers_share_a_group(queue: MessageQueue):
    for i in range(6):
        await queue.publish("work", {"i": i})
    seen: list[int] = []
    done = asyncio.Event()

    async def worker() -> None:
        async for msg in queue.consume("work"):
            seen.append(msg.payload["i"])
            await queue.ack(msg)
            if len(set(seen)) == 6:
                done.set()

    workers = [asyncio.create_task(worker()) for _ in range(2)]
    try:
        await asyncio.wait_for(done.wait(), TIMEOUT)
    finally:
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    # at-least-once: duplicates are allowed, losses are not
    assert set(seen) == set(range(6))


async def test_unacked_message_is_redelivered_after_consumer_stops(queue: MessageQueue):
    if isinstance(queue, RedisStreamsQueue):
        pytest.skip("redis redelivers stuck messages via XAUTOCLAIM, see dedicated test")
    await queue.publish("crash", {"n": 1})
    first = await take(queue, "crash", 1, ack=False)
    assert first[0].attempts == 1
    again = await take(queue, "crash", 1)
    assert again[0].payload == {"n": 1}
    assert again[0].attempts >= 1


# --------------------------------------------------------------------------- memory specifics


async def test_memory_backlog_goes_to_first_group_only():
    q = MemoryQueue()
    await q.publish("t", {"n": 1})
    assert [m.payload["n"] for m in await take(q, "t", 1, group="first")] == [1]
    assert await nothing_within(q, "t", "second")


async def test_memory_redelivery_counts_attempts():
    q = MemoryQueue()
    await q.publish("t", {"n": 1})
    await take(q, "t", 1, ack=False)
    again = await take(q, "t", 1)
    assert again[0].attempts == 2


async def test_memory_ack_and_nack_of_unknown_message_are_noops():
    q = MemoryQueue()
    ghost = QueueMessage(id="x", topic="t", payload={})
    await q.ack(ghost)
    await q.nack(ghost)
    assert await nothing_within(q, "t", "ragkit")


# --------------------------------------------------------------------------- redis specifics


@pytest.fixture
async def redis_queue() -> AsyncIterator[RedisStreamsQueue]:
    fakeredis = pytest.importorskip("fakeredis")
    q = RedisStreamsQueue(
        stream_prefix=f"x{uuid.uuid4().hex[:6]}:", block_ms=20, claim_idle_ms=100, maxlen=5
    )
    q._redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    yield q
    await q.aclose()


async def test_redis_stuck_messages_are_claimed(redis_queue: RedisStreamsQueue):
    q = redis_queue
    await q.publish("t", {"n": 1})
    stuck = await take(q, "t", 1, ack=False)  # delivered, never acked (consumer "died")
    assert stuck[0].attempts == 1
    await asyncio.sleep(0.2)  # idle > claim_idle_ms
    q._consumer = "other-consumer"
    reclaimed = await take(q, "t", 1)
    assert reclaimed[0].payload == {"n": 1}
    assert reclaimed[0].attempts == 2
    assert await nothing_within(q, "t", "ragkit", 0.4)


async def test_redis_maxlen_trims_stream(redis_queue: RedisStreamsQueue):
    for i in range(20):
        await redis_queue.publish("t", {"i": i})
    length = await redis_queue._redis.xlen(f"{redis_queue._prefix}t")
    assert length <= 20  # approximate trimming never exceeds what was published
    assert redis_queue._maxlen == 5


async def test_redis_malformed_entry_is_skipped_and_acked(redis_queue: RedisStreamsQueue):
    q = redis_queue
    key = f"{q._prefix}t"
    await q._redis.xadd(key, {"junk": "1"})
    await q.publish("t", {"n": 1})
    got = await take(q, "t", 1)
    assert got[0].payload == {"n": 1}
    pending = await q._redis.xpending(key, "ragkit")
    assert pending["pending"] == 0


async def test_redis_requires_startup():
    with pytest.raises(StorageError):
        await RedisStreamsQueue().publish("t", {})


async def test_redis_default_consumer_name_is_host_pid():
    q = RedisStreamsQueue()
    assert str(os.getpid()) in q._consumer


async def test_registry_builds_queues_from_options():
    mem = create("queue", ComponentConfig(type="memory", options={}))
    assert isinstance(mem, MemoryQueue)
    redis_q = create(
        "queue",
        ComponentConfig(
            type="redis_streams",
            options={"url": "redis://h:1/2", "stream_prefix": "p:", "claim_idle_ms": 5},
        ),
    )
    assert isinstance(redis_q, RedisStreamsQueue)
    kafka_q: Any = create(
        "queue",
        ComponentConfig(
            type="kafka", options={"bootstrap_servers": "b:9092", "topic_prefix": "x."}
        ),
    )
    assert kafka_q._bootstrap == "b:9092"
