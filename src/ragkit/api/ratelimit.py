"""Per-user sliding-window rate limiting (in-memory, optionally shared through Redis)."""

from __future__ import annotations

import math
import os
import time
import uuid
from collections import deque
from collections.abc import Callable
from typing import Annotated, Protocol

from fastapi import Depends, HTTPException, Request

from ragkit.api.auth import current_user
from ragkit.core.models import User
from ragkit.core.observability import get_logger

log = get_logger(__name__)

WINDOW_SECONDS = 60.0


class RateLimiter(Protocol):
    async def hit(self, key: str) -> float:
        """Register a request. Returns 0 when allowed, else seconds to wait."""
        ...

    async def aclose(self) -> None: ...


class InMemoryRateLimiter:
    def __init__(
        self, limit: int, window: float = WINDOW_SECONDS, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit = limit
        self.window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    async def hit(self, key: str) -> float:
        now = self._clock()
        q = self._hits.setdefault(key, deque())
        while q and q[0] <= now - self.window:
            q.popleft()
        if len(q) >= self.limit:
            return max(q[0] + self.window - now, 0.001)
        q.append(now)
        if len(self._hits) > 10_000:
            self._gc(now)
        return 0.0

    def _gc(self, now: float) -> None:
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= now - self.window]:
            del self._hits[k]

    async def aclose(self) -> None:
        self._hits.clear()


class RedisRateLimiter:
    """Sorted-set sliding window shared by all API replicas; degrades to memory on errors."""

    def __init__(self, url: str, limit: int, window: float = WINDOW_SECONDS, client=None) -> None:
        if client is None:
            from redis import asyncio as aioredis

            client = aioredis.from_url(url)
        self._redis = client
        self.limit = limit
        self.window = window
        self._fallback = InMemoryRateLimiter(limit, window)
        self._warned = False

    async def hit(self, key: str) -> float:
        redis_key = f"ragkit:rl:{key}"
        now = time.time()
        member = f"{now}:{uuid.uuid4().hex[:8]}"
        try:
            pipe = self._redis.pipeline()
            pipe.zremrangebyscore(redis_key, 0, now - self.window)
            pipe.zadd(redis_key, {member: now})
            pipe.zcard(redis_key)
            pipe.zrange(redis_key, 0, 0, withscores=True)
            pipe.expire(redis_key, int(self.window) + 1)
            _, _, count, oldest, _ = await pipe.execute()
            if count <= self.limit:
                return 0.0
            await self._redis.zrem(redis_key, member)
            return max(oldest[0][1] + self.window - now, 0.001) if oldest else self.window
        except Exception:
            if not self._warned:
                log.warning("Redis rate limiter unavailable, using in-memory fallback", exc_info=True)
                self._warned = True
            return await self._fallback.hit(key)

    async def aclose(self) -> None:
        try:
            await self._redis.aclose()
        except Exception:
            log.debug("redis close failed", exc_info=True)


class NoLimiter:
    async def hit(self, key: str) -> float:
        return 0.0

    async def aclose(self) -> None:
        return None


def build_limiter(limit: int) -> RateLimiter:
    """``limit <= 0`` disables limiting. ``RAGKIT_REDIS_URL`` shares counters across replicas."""
    if limit <= 0:
        return NoLimiter()
    url = os.environ.get("RAGKIT_REDIS_URL")
    if url:
        try:
            return RedisRateLimiter(url, limit)
        except ImportError:
            log.warning("RAGKIT_REDIS_URL set but 'redis' is not installed: in-memory limiter used")
    return InMemoryRateLimiter(limit)


async def enforce_chat_rate_limit(request: Request, user: Annotated[User, Depends(current_user)]) -> User:
    """Dependency: 429 + Retry-After when the user exceeds ``api.rate_limit_per_minute``."""
    limiter: RateLimiter = request.app.state.limiter
    retry_after = await limiter.hit(user.id)
    if retry_after > 0:
        raise HTTPException(
            status_code=429,
            detail="Trop de requêtes, réessayez dans quelques instants.",
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )
    return user


RateLimitedUser = Annotated[User, Depends(enforce_chat_rate_limit)]
