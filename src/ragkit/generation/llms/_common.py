"""Shared base for HTTP API LLMs (plain httpx, no vendor SDK)."""

from __future__ import annotations

import os
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from ragkit.core.errors import LLMError
from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatMessage, LLMDelta, LLMResult
from ragkit.generation._http import post_json, sse_data, stream_post_lines


class LLMTimeoutError(LLMError):
    """The provider did not answer in time."""


def env_key(*names: str) -> str | None:
    return next((os.environ[n] for n in names if os.environ.get(n)), None)


class HTTPLLM(LLM):
    """Handles client lifecycle, retries and SSE plumbing; subclasses map the wire format."""

    def __init__(
        self,
        *,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ):
        self.model_name = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.extra_headers = extra_headers or {}
        self.extra_body = extra_body or {}
        self._http: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout, connect=10.0))
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    # -- wire format, provided by subclasses
    @abstractmethod
    def _request(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None,
        max_tokens: int | None,
        model: str,
        json_mode: bool,
        stream: bool,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        """Return ``(url, json_payload, headers)``."""

    @abstractmethod
    def _parse_result(self, data: Any, model: str) -> LLMResult: ...

    @abstractmethod
    def _parse_stream(self, events: AsyncIterator[str]) -> AsyncIterator[LLMDelta]: ...

    # -- LLM interface
    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        model = model or self.model_name
        url, payload, headers = self._request(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
            json_mode=json_mode,
            stream=False,
        )
        started = time.perf_counter()
        response = await post_json(
            self.client,
            url,
            json=payload,
            headers=headers,
            max_retries=self.max_retries,
            backoff=self.retry_backoff,
            error_cls=LLMError,
            timeout_cls=LLMTimeoutError,
            label=f"{self.registry_name or type(self).__name__}",
        )
        try:
            result = self._parse_result(response.json(), model)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.registry_name}: unexpected response format: {exc}") from exc
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> AsyncIterator[LLMDelta]:
        url, payload, headers = self._request(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model or self.model_name,
            json_mode=False,
            stream=True,
        )
        lines = stream_post_lines(
            self.client,
            url,
            json=payload,
            headers=headers,
            max_retries=self.max_retries,
            backoff=self.retry_backoff,
            error_cls=LLMError,
            timeout_cls=LLMTimeoutError,
            label=f"{self.registry_name or type(self).__name__}",
        )
        try:
            async for delta in self._parse_stream(sse_data(lines)):
                yield delta
        finally:
            await lines.aclose()
