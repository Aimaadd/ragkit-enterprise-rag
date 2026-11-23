from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.interfaces import Reranker
from ragkit.core.models import RetrievedChunk
from ragkit.core.registry import register
from ragkit.retrieval.rerankers._base import select_top


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


@register("reranker", "cross_encoder", "cross-encoder")
class CrossEncoderReranker(Reranker):
    """Local cross-encoder (sentence-transformers, ``ragkit[ml]``), default bge-reranker-v2-m3.

    The model is loaded lazily on first use (or ``startup``); inference runs in a thread.
    Raw logits are mapped to 0..1 with a sigmoid.
    """

    def __init__(
        self,
        model: str = "BAAI/bge-reranker-v2-m3",
        *,
        batch_size: int = 16,
        max_length: int = 512,
        device: str | None = None,
        max_chars: int = 4000,
    ):
        self.model_name = model
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.max_chars = max_chars
        self._model: Any = None
        self._lock = asyncio.Lock()

    def _load(self) -> Any:
        st = optional_import("sentence_transformers", "ml")
        return st.CrossEncoder(self.model_name, max_length=self.max_length, device=self.device)

    async def startup(self) -> None:
        await self._ensure_model()

    async def _ensure_model(self) -> Any:
        async with self._lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load)
        return self._model

    def _predict(self, model: Any, pairs: list[tuple[str, str]]) -> list[float]:
        # Ask for raw logits whatever the library default activation is (arg renamed in v4).
        kwargs: dict[str, Any] = {"batch_size": self.batch_size, "show_progress_bar": False}
        try:
            identity = optional_import("torch", "ml").nn.Identity()
            try:
                scores = model.predict(pairs, activation_fn=identity, **kwargs)
            except TypeError:
                scores = model.predict(pairs, activation_fct=identity, **kwargs)
        except Exception:
            scores = model.predict(pairs, **kwargs)
        return [float(s) for s in scores]

    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = await self._ensure_model()
        pairs = [(query, c.content[: self.max_chars]) for c in candidates]
        logits = await asyncio.to_thread(self._predict, model, pairs)
        return select_top(candidates, [(i, _sigmoid(s)) for i, s in enumerate(logits)], top_k)
