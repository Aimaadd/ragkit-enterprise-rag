from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import httpx

from ragkit.core.errors import ConfigError
from ragkit.core.registry import register
from ragkit.indexing._http import EmbeddingError, post_json
from ragkit.indexing.embedders._base import BatchedEmbedder, e5_prefixes, known_dimension


@register("embedder", "openai_compatible")
class OpenAICompatibleEmbedder(BatchedEmbedder):
    """``POST {base_url}/embeddings`` (OpenAI schema).

    Works with OpenAI, Azure OpenAI, Mistral, Ollama (``/v1``), vLLM and HF TEI
    (``/v1/embeddings``). E5 models get ``query: `` / ``passage: `` prefixes automatically
    unless ``query_prefix`` / ``document_prefix`` are given (``""`` disables). ``api_key`` falls
    back to ``OPENAI_API_KEY`` only when ``base_url`` is api.openai.com.

    Azure mode is enabled by ``api_version``: the URL becomes
    ``{base_url}/openai/deployments/{deployment or model}/embeddings?api-version=...`` and the
    key is sent in the ``api-key`` header.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        dimension: int | None = None,
        batch_size: int = 64,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        send_dimensions: bool = False,
        normalize: bool = True,
        timeout: float = 60.0,
        max_retries: int = 5,
        retry_backoff: float = 0.5,
        extra_headers: dict[str, str] | None = None,
        api_version: str | None = None,
        deployment: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ):
        dim = dimension or known_dimension(model)
        if not dim:
            raise ConfigError(f"embedder '{model}': 'dimension' is required for unknown models")
        self.model_name = model
        self.dimension = int(dim)
        self.base_url = base_url.rstrip("/")
        # the env key is only a fallback for api.openai.com: never leak it to another host
        env_key = (
            os.environ.get("OPENAI_API_KEY")
            if "://api.openai.com/" in f"{self.base_url}/"
            else None
        )
        self.api_key = api_key or env_key or None
        self.batch_size = batch_size
        default_q, default_d = e5_prefixes(model)
        self.query_prefix = default_q if query_prefix is None else query_prefix
        self.document_prefix = default_d if document_prefix is None else document_prefix
        self.send_dimensions = send_dimensions
        self.normalize = normalize
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.extra_headers = dict(extra_headers or {})
        self.api_version = api_version
        self.deployment = deployment or model
        self.extra_body = dict(extra_body or {})
        self._client: httpx.AsyncClient | None = None

    # -- http

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    @property
    def url(self) -> str:
        if self.api_version:
            return f"{self.base_url}/openai/deployments/{self.deployment}/embeddings"
        return f"{self.base_url}/embeddings"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            if self.api_version:
                headers.setdefault("api-key", self.api_key)
            else:
                headers.setdefault("Authorization", f"Bearer {self.api_key}")
        return headers

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        body: dict[str, Any] = {"input": texts, **self.extra_body}
        if not self.api_version:
            body["model"] = self.model_name
        if self.send_dimensions:
            body["dimensions"] = self.dimension
        data = await post_json(
            self._http(),
            self.url,
            body,
            headers=self._headers(),
            params={"api-version": self.api_version} if self.api_version else None,
            max_retries=self.max_retries,
            backoff=self.retry_backoff,
        )
        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(texts):
            raise EmbeddingError(
                f"Unexpected embeddings response from {self.url}: {str(data)[:200]}"
            )
        items = sorted(items, key=lambda it: it.get("index", 0))
        vectors = [it["embedding"] for it in items]
        for v in vectors:
            if len(v) != self.dimension:
                raise EmbeddingError(
                    f"Model '{self.model_name}' returned {len(v)} dims, configured {self.dimension}"
                    + ("" if self.send_dimensions else " (set `dimension`/`send_dimensions`)")
                )
        return self._post(vectors)

    async def _embed(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in self._batches([prefix + t for t in texts]):
            out.extend(await self._embed_batch(batch))
        return out

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, self.document_prefix)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], self.query_prefix))[0]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def healthcheck(self) -> bool:
        try:
            await self.embed_query("ping")
            return True
        except Exception:
            return False
