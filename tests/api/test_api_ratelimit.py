from __future__ import annotations

import pytest

from ragkit.api.ratelimit import (
    InMemoryRateLimiter,
    NoLimiter,
    RedisRateLimiter,
    build_limiter,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def test_sliding_window():
    clock = Clock()
    limiter = InMemoryRateLimiter(2, window=60, clock=clock)
    assert await limiter.hit("u") == 0
    clock.now += 10
    assert await limiter.hit("u") == 0
    clock.now += 10
    wait = await limiter.hit("u")
    assert wait == pytest.approx(40)  # first hit leaves the window 60s after t=1000
    clock.now += 41
    assert await limiter.hit("u") == 0  # slot freed
    assert await limiter.hit("other") == 0  # independent users


def test_build_limiter(monkeypatch):
    monkeypatch.delenv("RAGKIT_REDIS_URL", raising=False)
    assert isinstance(build_limiter(0), NoLimiter)
    assert isinstance(build_limiter(5), InMemoryRateLimiter)


async def test_redis_limiter_shared_counter():
    fakeredis = pytest.importorskip("fakeredis")
    redis = fakeredis.FakeAsyncRedis()
    a = RedisRateLimiter("redis://unused", 2, client=redis)
    b = RedisRateLimiter("redis://unused", 2, client=redis)  # another API replica
    assert await a.hit("u") == 0
    assert await b.hit("u") == 0
    assert await a.hit("u") > 0
    assert await b.hit("u") > 0
    assert await a.hit("v") == 0


async def test_redis_failure_falls_back_to_memory():
    class Broken:
        def pipeline(self):
            raise ConnectionError("down")

    limiter = RedisRateLimiter("redis://unused", 1, client=Broken())
    assert await limiter.hit("u") == 0
    assert await limiter.hit("u") > 0  # still limited, by the local fallback
