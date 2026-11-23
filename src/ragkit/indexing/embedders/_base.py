from __future__ import annotations

from collections.abc import Sequence

from ragkit.core.interfaces import Embedder
from ragkit.indexing._common import l2_normalize

KNOWN_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "bge-m3": 1024,
    "multilingual-e5-large": 1024,
    "multilingual-e5-base": 768,
    "multilingual-e5-small": 384,
    "mistral-embed": 1024,
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
    "all-minilm-l6-v2": 384,
    "paraphrase-multilingual-minilm-l12-v2": 384,
    "embed-multilingual-v3.0": 1024,
    "embed-english-v3.0": 1024,
    "embed-multilingual-light-v3.0": 384,
    "embed-v4.0": 1536,
}


def known_dimension(model: str) -> int | None:
    """Dimension of a well-known model (``BAAI/bge-m3``, ``bge-m3:latest`` -> 1024)."""
    key = model.lower().rsplit("/", 1)[-1].split(":", 1)[0]
    return KNOWN_DIMENSIONS.get(key)


def e5_prefixes(model: str) -> tuple[str, str]:
    """(query_prefix, document_prefix): E5 models require ``query: `` / ``passage: ``."""
    return ("query: ", "passage: ") if "e5" in model.lower() else ("", "")


class BatchedEmbedder(Embedder):
    """Shared helpers: prefixes, batching and optional L2 normalization."""

    query_prefix: str = ""
    document_prefix: str = ""
    normalize: bool = True
    batch_size: int = 64

    def _post(self, vectors: list[list[float]]) -> list[list[float]]:
        return [l2_normalize(v) for v in vectors] if self.normalize else vectors

    def _batches(self, texts: Sequence[str]) -> list[list[str]]:
        n = max(1, self.batch_size)
        return [list(texts[i : i + n]) for i in range(0, len(texts), n)]
