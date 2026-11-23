from __future__ import annotations

import asyncio
import hashlib
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ragkit.core.interfaces import Embedder
from ragkit.core.registry import register
from ragkit.indexing.text import Analyzer, fold

_PUNCT = ".,;:!?()[]{}\"'«»*#>"


@register("embedder", "hash")
class HashEmbedder(Embedder):
    """Deterministic, dependency-free embedder based on signed feature hashing.

    Features: analyzed word unigrams and bigrams plus character 3-grams, hashed into
    ``dimension`` buckets and L2-normalized. Texts sharing words/stems/substrings get a high
    cosine similarity, which is enough for a sensible offline demo and for tests.
    """

    def __init__(
        self,
        dimension: int = 384,
        language: str = "fr",
        char_ngrams: bool = True,
        bigrams: bool = True,
        model_name: str | None = None,
    ):
        self.dimension = int(dimension)
        self.model_name = model_name or f"hash-{self.dimension}"
        self.char_ngrams = char_ngrams
        self.bigrams = bigrams
        self._analyzer = Analyzer(language)

    def _features(self, text: str) -> Counter[str]:
        words = self._analyzer.tokens(text)
        feats: Counter[str] = Counter(f"u:{w}" for w in words)
        if self.bigrams:
            feats.update(f"b:{a}|{b}" for a, b in zip(words, words[1:], strict=False))
        if self.char_ngrams:
            for word in fold(text).split():
                word = word.strip(_PUNCT)
                padded = f" {word} "
                for i in range(len(padded) - 2):
                    feats[f"c:{padded[i : i + 3]}"] += 0.35
        return feats

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float64)
        for feat, count in self._features(text).items():
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[h % self.dimension] += sign * (1.0 + math.log(count) if count >= 1 else count)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if len(texts) <= 8:
            return [self._embed(t) for t in texts]
        return await asyncio.to_thread(lambda: [self._embed(t) for t in texts])

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
