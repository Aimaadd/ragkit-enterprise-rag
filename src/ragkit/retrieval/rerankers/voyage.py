from __future__ import annotations

from typing import Any

from ragkit.core.registry import register
from ragkit.retrieval.rerankers._base import HTTPReranker


@register("reranker", "voyage")
class VoyageReranker(HTTPReranker):
    """Voyage AI rerank (https://api.voyageai.com/v1/rerank)."""

    default_base_url = "https://api.voyageai.com/v1"
    default_model = "rerank-2"
    env_keys = ("VOYAGE_API_KEY",)

    def _payload(self, query: str, documents: list[str], top_k: int) -> dict[str, Any]:
        return {"model": self.model, "query": query, "documents": documents, "top_k": top_k}

    def _parse(self, data: Any) -> list[tuple[int, float]]:
        return [(int(r["index"]), float(r["relevance_score"])) for r in data["data"]]
