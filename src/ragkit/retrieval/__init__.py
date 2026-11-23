"""Retrieval: query processing, hybrid search, fusion, reranking."""

from __future__ import annotations

from typing import Any

__all__ = ["HybridRetriever", "RetrievalResult", "rrf"]


def __getattr__(name: str) -> Any:  # lazy re-exports keep `import ragkit.retrieval` cheap
    if name in {"HybridRetriever", "RetrievalResult"}:
        from ragkit.retrieval import hybrid

        return getattr(hybrid, name)
    if name == "rrf":
        from ragkit.retrieval.fusion import rrf

        return rrf
    raise AttributeError(name)
