from __future__ import annotations

from collections.abc import Sequence

from ragkit.core.interfaces import Reranker
from ragkit.core.models import RetrievedChunk
from ragkit.core.registry import register


@register("reranker", "none")
class NoReranker(Reranker):
    """Passthrough: keeps the fused (RRF) order, ``rerank_score`` stays None."""

    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        return list(candidates[:top_k])
