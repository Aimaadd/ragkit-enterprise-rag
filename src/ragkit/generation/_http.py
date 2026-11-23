"""HTTP plumbing shared by API-backed LLMs and rerankers: bounded retries, SSE streaming."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ragkit.core.errors import RagkitError

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def backoff_delay(attempt: int, base: float, response: httpx.Response | None = None) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
    return min(base * (2**attempt), 8.0)


def _body(response: httpx.Response) -> str:
    try:
        return response.text[:500]
    except Exception:  # streaming response not read
        return ""


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    json: Any,
    headers: dict[str, str],
    max_retries: int = 2,
    backoff: float = 0.5,
    error_cls: type[RagkitError] = RagkitError,
    timeout_cls: type[RagkitError] | None = None,
    label: str = "request",
) -> httpx.Response:
    """POST JSON, retrying transient failures (429/5xx/network) with exponential backoff."""
    attempt = 0
    while True:
        try:
            response = await client.post(url, json=json, headers=headers)
        except httpx.TimeoutException as exc:
            if attempt < max_retries:
                await asyncio.sleep(backoff_delay(attempt, backoff))
                attempt += 1
                continue
            raise (timeout_cls or error_cls)(
                f"{label}: timeout ({exc.__class__.__name__})"
            ) from exc
        except httpx.HTTPError as exc:
            if attempt < max_retries:
                await asyncio.sleep(backoff_delay(attempt, backoff))
                attempt += 1
                continue
            raise error_cls(f"{label}: network error: {exc}") from exc
        if response.status_code in RETRY_STATUS and attempt < max_retries:
            await asyncio.sleep(backoff_delay(attempt, backoff, response))
            attempt += 1
            continue
        if response.status_code >= 400:
            raise error_cls(f"{label}: HTTP {response.status_code}: {_body(response)}")
        return response


async def stream_post_lines(
    client: httpx.AsyncClient,
    url: str,
    *,
    json: Any,
    headers: dict[str, str],
    max_retries: int = 2,
    backoff: float = 0.5,
    error_cls: type[RagkitError] = RagkitError,
    timeout_cls: type[RagkitError] | None = None,
    label: str = "stream",
) -> AsyncIterator[str]:
    """POST and yield response lines. Retries only until the first line has been received."""
    attempt = 0
    started = False
    while True:
        delay: float | None = None
        try:
            async with client.stream("POST", url, json=json, headers=headers) as response:
                if response.status_code >= 400:
                    await response.aread()
                    if response.status_code in RETRY_STATUS and attempt < max_retries:
                        delay = backoff_delay(attempt, backoff, response)
                    else:
                        raise error_cls(f"{label}: HTTP {response.status_code}: {_body(response)}")
                else:
                    async for line in response.aiter_lines():
                        started = True
                        yield line
                    return
        except httpx.TimeoutException as exc:
            if started or attempt >= max_retries:
                raise (timeout_cls or error_cls)(f"{label}: timeout") from exc
            delay = backoff_delay(attempt, backoff)
        except httpx.HTTPError as exc:
            if started or attempt >= max_retries:
                raise error_cls(f"{label}: network error: {exc}") from exc
            delay = backoff_delay(attempt, backoff)
        await asyncio.sleep(delay or 0.0)
        attempt += 1


async def sse_data(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    """Yield the payload of each ``data:`` line of a server-sent-events stream."""
    async for line in lines:
        if line.startswith("data:"):
            yield line[5:].strip()
