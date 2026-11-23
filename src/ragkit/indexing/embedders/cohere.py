from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import httpx

from ragkit.core.errors import ConfigError
from ragkit.core.registry import register
from ragkit.indexing._http import EmbeddingError, post_json
from ragkit.indexing.embedders._base import BatchedEmbedder, known_dimension


@register("embedder", "cohere")
class CohereEmbedder(BatchedEmbedder):
    """Cohere v2 ``/embed`` with ``search_document`` / ``search_query`` input types.

    ``output_dimension`` (embed-v4.0 only) maps to Cohere's ``output_dimension`` parameter.
    """

    def __init__(
        self,
        model: str = "embed-multilingual-v3.0",
        api_key: str | None = None,
        base_url: str = "https://api.cohere.com",
        dimension: int | None = None,
        batch_size: int = 96,
        normalize: bool = True,
        truncate: str = "END",
        timeout: float = 60.0,
        max_retries: int = 5,
        retry_backoff: float = 0.5,
        output_dimension: int | None = None,
    ):
        dim = output_dimension or dimension or known_dimension(model)
        if not dim:
            raise ConfigError(f"embedder '{model}': 'dimension' is required for unknown models")
        self.model_name = model
        self.dimension = int(dim)
        self.output_dimension = output_dimension
        self.api_key = api_key or os.environ.get("COHERE_API_KEY") or os.environ.get("CO_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.batch_size = min(batch_size, 96)  # Cohere hard limit
        self.normalize = normalize
        self.truncate = truncate
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._client: httpx.AsyncClient | None = None

    async def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        out: list[list[float]] = []
        for batch in self._batches(texts):
            body: dict[str, Any] = {
                "model": self.model_name,
                "texts": batch,
                "input_type": input_type,
                "embedding_types": ["float"],
                "truncate": self.truncate,
            }
            if self.output_dimension:
                body["output_dimension"] = self.output_dimension
            data = await post_json(
                self._client,
                f"{self.base_url}/v2/embed",
                body,
                headers=headers,
                max_retries=self.max_retries,
                backoff=self.retry_backoff,
            )
            try:
                vectors = data["embeddings"]["float"]
            except (KeyError, TypeError) as exc:
                raise EmbeddingError(f"Unexpected Cohere response: {str(data)[:200]}") from exc
            if len(vectors) != len(batch) or any(len(v) != self.dimension for v in vectors):
                raise EmbeddingError(
                    f"Cohere '{self.model_name}' returned unexpected shape (expected "
                    f"{len(batch)}x{self.dimension})"
                )
            out.extend(self._post(vectors))
        return out

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, "search_document")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "search_query"))[0]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
