from __future__ import annotations

from typing import Any

from ragkit.core.registry import register
from ragkit.retrieval.rerankers._base import HTTPReranker


@register("reranker", "jina")
class JinaReranker(HTTPReranker):
    """Jina Reranker API (https://api.jina.ai/v1/rerank)."""

    default_base_url = "https://api.jina.ai/v1"
    default_model = "jina-reranker-v2-base-multilingual"
    env_keys = ("JINA_API_KEY",)

    def _payload(self, query: str, documents: list[str], top_k: int) -> dict[str, Any]:
        return {"model": self.model, "query": query, "documents": documents, "top_n": top_k}

    def _parse(self, data: Any) -> list[tuple[int, float]]:
        return [(int(r["index"]), float(r["relevance_score"])) for r in data["results"]]
