from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.registry import register
from ragkit.indexing.embedders._base import BatchedEmbedder, e5_prefixes, known_dimension


@register("embedder", "sentence_transformers")
class SentenceTransformersEmbedder(BatchedEmbedder):
    """Local embeddings with sentence-transformers (``uv sync --extra ml``).

    The model is loaded lazily (first use or ``startup``), off the event loop. E5 models get
    their ``query: `` / ``passage: `` prefixes by default.
    """

    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        device: str | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        dimension: int | None = None,
        trust_remote_code: bool = False,
    ):
        self.model_name = model
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        default_q, default_d = e5_prefixes(model)
        self.query_prefix = default_q if query_prefix is None else query_prefix
        self.document_prefix = default_d if document_prefix is None else document_prefix
        self.trust_remote_code = trust_remote_code
        self._dimension = dimension or known_dimension(model)
        self._model: Any = None
        self._lock = asyncio.Lock()

    def _load(self) -> Any:
        if self._model is None:
            st = optional_import("sentence_transformers", "ml")
            self._model = st.SentenceTransformer(
                self.model_name, device=self.device, trust_remote_code=self.trust_remote_code
            )
            self._dimension = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dimension(self) -> int:  # type: ignore[override]
        if self._dimension is None:
            self._load()
        return int(self._dimension or 0)

    @dimension.setter
    def dimension(self, value: int) -> None:
        self._dimension = value

    async def startup(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._load)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [list(map(float, v)) for v in vectors]

    async def _embed(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        async with self._lock:  # one model, one batch at a time
            return await asyncio.to_thread(self._encode, [prefix + t for t in texts])

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, self.document_prefix)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], self.query_prefix))[0]
