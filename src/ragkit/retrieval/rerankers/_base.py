"""Shared base for rerankers calling a hosted /rerank HTTP API."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import httpx

from ragkit.core.errors import ConfigError, RetrievalError
from ragkit.core.interfaces import Reranker
from ragkit.core.models import RetrievedChunk
from ragkit.generation._http import post_json


def with_score(chunk: RetrievedChunk, score: float) -> RetrievedChunk:
    score = float(score)
    return chunk.model_copy(update={"rerank_score": score, "score": score})


def select_top(
    candidates: Sequence[RetrievedChunk], scored: Sequence[tuple[int, float]], top_k: int
) -> list[RetrievedChunk]:
    """Apply ``(index, score)`` pairs to candidates, sort by score (stable) and truncate."""
    out = [with_score(candidates[i], s) for i, s in scored if 0 <= i < len(candidates)]
    out.sort(key=lambda c: -(c.rerank_score or 0.0))
    return out[:top_k]


class HTTPReranker(Reranker):
    """Subclasses define the endpoint, payload and response parsing."""

    default_base_url = ""
    default_model = ""
    env_keys: tuple[str, ...] = ()
    path = "/rerank"
    requires_key = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        max_chars: int = 4000,
        extra_headers: dict[str, str] | None = None,
    ):
        self.api_key = api_key or next(
            (os.environ[k] for k in self.env_keys if os.environ.get(k)), None
        )
        self.model = model or self.default_model
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_chars = max_chars
        self.extra_headers = extra_headers or {}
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

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, query: str, documents: list[str], top_k: int) -> dict[str, Any]:
        raise NotImplementedError

    def _parse(self, data: Any) -> list[tuple[int, float]]:
        raise NotImplementedError

    async def _call(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        if self.requires_key and not self.api_key:
            raise ConfigError(
                f"{type(self).__name__}: api_key missing (option api_key or env {'/'.join(self.env_keys)})"
            )
        response = await post_json(
            self.client,
            f"{self.base_url}{self.path}",
            json=self._payload(query, documents, top_k),
            headers=self._headers(),
            max_retries=self.max_retries,
            error_cls=RetrievalError,
            label=f"{self.registry_name} rerank",
        )
        try:
            return self._parse(response.json())
        except (ValueError, KeyError, TypeError) as exc:
            raise RetrievalError(f"{self.registry_name} rerank: invalid response") from exc

    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        docs = [c.content[: self.max_chars] for c in candidates]
        return select_top(candidates, await self._call(query, docs, top_k), top_k)
