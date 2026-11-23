"""Exact + near-duplicate detection (pure python): SHA-256 of normalised text and 64-bit SimHash."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_MASK = (1 << 64) - 1


def normalize_for_hash(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(_TOKEN_RE.findall(text))


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def _h64(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


def simhash(text: str, shingle: int = 3) -> int:
    """64-bit SimHash over word shingles (robust to small edits)."""
    words = normalize_for_hash(text).split()
    if not words:
        return 0
    feats = (
        [" ".join(words[i : i + shingle]) for i in range(max(len(words) - shingle + 1, 1))]
        if len(words) >= shingle
        else words
    )
    weights: dict[str, int] = defaultdict(int)
    for f in feats:
        weights[f] += 1
    acc = [0] * 64
    for f, w in weights.items():
        h = _h64(f)
        for bit in range(64):
            acc[bit] += w if (h >> bit) & 1 else -w
    return sum(1 << bit for bit in range(64) if acc[bit] > 0) & _MASK


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@dataclass(frozen=True)
class Fingerprint:
    text_hash: str
    simhash: int
    n_words: int

    def to_dict(self) -> dict[str, Any]:
        return {"text_hash": self.text_hash, "simhash": f"{self.simhash:016x}", "n_words": self.n_words}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fingerprint | None:
        try:
            return cls(str(data["text_hash"]), int(str(data["simhash"]), 16), int(data.get("n_words", 0)))
        except (KeyError, ValueError, TypeError):
            return None


def fingerprint(text: str) -> Fingerprint:
    return Fingerprint(text_hash(text), simhash(text), len(normalize_for_hash(text).split()))


@dataclass(frozen=True)
class DuplicateMatch:
    document_id: UUID
    kind: str  # "exact" | "near"
    distance: int = 0


class DuplicateIndex:
    """In-memory LSH index over fingerprints.

    ``group`` (e.g. ``(source_system, source_id)``) lets callers ignore other versions of the
    same source document. Near matching needs ``min_words`` words (SimHash is noisy on tiny texts).
    """

    def __init__(self, max_distance: int = 4, near: bool = True, min_words: int = 30) -> None:
        self.max_distance = max_distance
        self.near = near
        self.min_words = min_words
        self._bands = max_distance + 1  # pigeonhole: distance <= d => one of d+1 bands is identical
        self._bounds = [i * 64 // self._bands for i in range(self._bands + 1)]
        self._exact: dict[str, dict[UUID, Hashable]] = defaultdict(dict)
        self._buckets: dict[tuple[int, int], set[UUID]] = defaultdict(set)
        self._items: dict[UUID, tuple[Fingerprint, Hashable]] = {}

    def __len__(self) -> int:
        return len(self._items)

    def _band_keys(self, sim: int) -> list[tuple[int, int]]:
        return [
            (i, (sim >> lo) & ((1 << (hi - lo)) - 1))
            for i, (lo, hi) in enumerate(zip(self._bounds, self._bounds[1:], strict=False))
        ]

    def add(self, document_id: UUID, fp: Fingerprint, group: Hashable = None) -> None:
        self.remove(document_id)
        self._items[document_id] = (fp, group)
        self._exact[fp.text_hash][document_id] = group
        if self.near and fp.n_words >= self.min_words:
            for key in self._band_keys(fp.simhash):
                self._buckets[key].add(document_id)

    def remove(self, document_id: UUID) -> None:
        item = self._items.pop(document_id, None)
        if item is None:
            return
        fp, _ = item
        self._exact[fp.text_hash].pop(document_id, None)
        if not self._exact[fp.text_hash]:
            del self._exact[fp.text_hash]
        for key in self._band_keys(fp.simhash):
            if key in self._buckets:
                self._buckets[key].discard(document_id)

    def find(self, fp: Fingerprint, group: Hashable = None) -> DuplicateMatch | None:
        """Best match among indexed documents of a different ``group``."""
        for doc_id, g in self._exact.get(fp.text_hash, {}).items():
            if group is None or g != group:
                return DuplicateMatch(doc_id, "exact", 0)
        if not self.near or fp.n_words < self.min_words:
            return None
        best: DuplicateMatch | None = None
        candidates: set[UUID] = set()
        for key in self._band_keys(fp.simhash):
            candidates |= self._buckets.get(key, set())
        for doc_id in candidates:
            other, g = self._items[doc_id]
            if (group is not None and g == group) or other.n_words < self.min_words:
                continue
            d = hamming(fp.simhash, other.simhash)
            if d <= self.max_distance and (best is None or d < best.distance):
                best = DuplicateMatch(doc_id, "near", d)
        return best
