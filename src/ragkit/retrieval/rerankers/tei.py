from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from ragkit.core.models import RetrievedChunk
from ragkit.core.registry import register
from ragkit.retrieval.rerankers._base import HTTPReranker, select_top


@register("reranker", "tei")
class TEIReranker(HTTPReranker):
    """HuggingFace text-embeddings-inference ``POST /rerank`` (self-hosted, GPU or CPU).

    Texts are sent in batches (TEI limits ``--max-client-batch-size``, 32 by default) and
    scored concurrently. TEI returns sigmoid-normalized scores unless ``raw_scores`` is true.
    """

    default_base_url = "http://localhost:8081"
    requires_key = False
    env_keys = ("TEI_API_KEY",)

    def __init__(self, *, batch_size: int = 32, truncate: bool = True, **kwargs: Any):
        super().__init__(**kwargs)
        self.batch_size = max(1, batch_size)
        self.truncate = truncate

    def _payload(self, query: str, documents: list[str], top_k: int) -> dict[str, Any]:
        return {"query": query, "texts": documents, "raw_scores": False, "truncate": self.truncate}

    def _parse(self, data: Any) -> list[tuple[int, float]]:
        return [(int(r["index"]), float(r["score"])) for r in data]

    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        docs = [c.content[: self.max_chars] for c in candidates]
        starts = range(0, len(docs), self.batch_size)
        batches = await asyncio.gather(
            *(self._call(query, docs[s : s + self.batch_size], top_k) for s in starts)
        )
        scored = [
            (s + i, score) for s, batch in zip(starts, batches, strict=True) for i, score in batch
        ]
        return select_top(candidates, scored, top_k)
