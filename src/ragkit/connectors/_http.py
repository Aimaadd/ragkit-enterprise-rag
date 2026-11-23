"""Shared HTTP client for connectors: retries with exponential backoff + jitter,
``Retry-After`` support, client-side rate limiting and pluggable auth headers."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ragkit.core.errors import ConnectorError
from ragkit.core.observability import get_logger

log = get_logger(__name__)

RETRY_STATUSES = {408, 425, 429, 500, 502, 503, 504}
AuthHeaders = Callable[[], Awaitable[dict[str, str]]]


class RateLimiter:
    def __init__(self, per_second: float | None):
        self.interval = 1.0 / per_second if per_second else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            if self._next > now:
                await asyncio.sleep(self._next - now)
            self._next = max(now, self._next) + self.interval


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("Retry-After")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class HttpClient:
    def __init__(
        self,
        base_url: str = "",
        *,
        headers: dict[str, str] | None = None,
        auth: httpx.Auth | tuple[str, str] | None = None,
        auth_headers: AuthHeaders | None = None,
        timeout: float = 30.0,
        max_retries: int = 5,
        backoff_base: float = 0.5,
        backoff_max: float = 60.0,
        rate_limit_per_sec: float | None = None,
        verify: bool | str = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            auth=auth,
            timeout=timeout,
            verify=verify,
            transport=transport,
            follow_redirects=True,
        )
        self._auth_headers = auth_headers
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.limiter = RateLimiter(rate_limit_per_sec)

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        attempt = 0
        while True:
            await self.limiter.wait()
            headers = dict(kwargs.pop("headers", None) or {})
            if self._auth_headers:
                headers.update(await self._auth_headers())
            try:
                resp = await self._client.request(method, url, headers=headers, **kwargs)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise ConnectorError(f"{method} {url} failed: {exc}") from exc
                delay = self._delay(attempt, None)
            else:
                if resp.status_code not in RETRY_STATUSES or attempt >= self.max_retries:
                    return resp
                delay = self._delay(attempt, _retry_after(resp))
            kwargs["headers"] = headers
            attempt += 1
            log.debug("Retrying %s %s in %.1fs (attempt %d)", method, url, delay, attempt)
            await asyncio.sleep(delay)

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self.backoff_max)
        exp = min(self.backoff_max, self.backoff_base * (2**attempt))
        return exp * (0.5 + random.random() / 2)

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.request("POST", url, **kwargs)

    async def get_json(self, url: str, **kwargs: Any) -> Any:
        resp = await self.get(url, **kwargs)
        raise_for_status(resp)
        return resp.json()

    async def aclose(self) -> None:
        await self._client.aclose()


def raise_for_status(resp: httpx.Response) -> None:
    if resp.is_success:
        return
    snippet = resp.text[:300] if resp.content else ""
    raise ConnectorError(f"HTTP {resp.status_code} for {resp.request.method} {resp.url}: {snippet}")
