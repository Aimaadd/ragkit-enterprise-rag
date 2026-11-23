"""HTTP helper with exponential backoff on 429/5xx, shared by the API-based embedders."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx

from ragkit.core.errors import RagkitError
from ragkit.core.observability import get_logger

log = get_logger(__name__)

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class EmbeddingError(RagkitError):
    """The embedding provider returned an error or an unusable response."""


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    max_retries: int = 5,
    backoff: float = 0.5,
) -> dict[str, Any]:
    """POST JSON and return the decoded body; retries transient failures with backoff."""
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        delay = min(backoff * 2**attempt, 30.0) * (0.75 + random.random() / 2)
        try:
            resp = await client.post(url, json=payload, headers=headers, params=params)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last = exc
        else:
            if resp.status_code < 400:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise EmbeddingError(f"Invalid JSON from {url}: {resp.text[:200]}") from exc
            last = EmbeddingError(f"{url} -> HTTP {resp.status_code}: {resp.text[:300]}")
            if resp.status_code not in RETRY_STATUS:
                raise last
            retry_after = resp.headers.get("retry-after")
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                delay = max(delay, min(float(retry_after), 60.0))
        if attempt < max_retries:
            log.warning(
                "embedding request failed (%s), retry %d/%d", last, attempt + 1, max_retries
            )
            await asyncio.sleep(delay)
    raise EmbeddingError(f"Giving up on {url} after {max_retries + 1} attempts: {last}") from last
