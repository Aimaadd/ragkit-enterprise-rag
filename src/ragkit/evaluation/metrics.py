"""Pure metric functions. Retrieval metrics work on *source ids* (documents), ranked and
de-duplicated: several chunks of the same document count once, at the rank of the first."""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Sequence


def dedupe(ranked: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(ranked))


def recall_at_k(retrieved: Sequence[str], expected: Collection[str], k: int) -> float:
    """Fraction of expected sources found in the top-k distinct retrieved sources."""
    wanted = set(expected)
    if not wanted:
        return 0.0
    return len(wanted & set(dedupe(retrieved)[:k])) / len(wanted)


def hit_rate(retrieved: Sequence[str], expected: Collection[str], k: int) -> float:
    """1.0 when at least one expected source is in the top-k, else 0.0."""
    return 1.0 if set(expected) & set(dedupe(retrieved)[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], expected: Collection[str], k: int | None = None) -> float:
    wanted = set(expected)
    for rank, source in enumerate(dedupe(retrieved)[:k], 1):
        if source in wanted:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], expected: Collection[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    wanted = set(expected)
    if not wanted:
        return 0.0
    ranked = dedupe(retrieved)[:k]
    dcg = sum(1.0 / math.log2(rank + 1) for rank, s in enumerate(ranked, 1) if s in wanted)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(wanted), k) + 1))
    return dcg / ideal if ideal else 0.0


def no_answer_correct(answerable: bool, answered: bool) -> bool:
    """Unanswerable questions must be refused; answerable ones must not be."""
    return answered == answerable


def citation_accuracy(cited: Sequence[str], expected: Collection[str]) -> float:
    """1.0 if the answer cites at least one expected source (so cited ⊆ expected also scores 1),
    0.0 if it cites nothing or only unexpected documents."""
    return 1.0 if set(cited) & set(expected) else 0.0


def citation_precision(cited: Sequence[str], expected: Collection[str]) -> float:
    """Share of distinct cited sources that are expected (0.0 when nothing is cited)."""
    distinct = dedupe(cited)
    if not distinct:
        return 0.0
    return len([c for c in distinct if c in set(expected)]) / len(distinct)


def acl_leaks(
    must_not_cite: Collection[str], *, cited: Iterable[str] = (), retrieved: Iterable[str] = ()
) -> list[str]:
    """Forbidden sources that were cited or even retrieved for this user (must be empty)."""
    forbidden = set(must_not_cite)
    return sorted(forbidden & (set(cited) | set(retrieved)))


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (p in 0..100); 0.0 for an empty list."""
    if not values:
        return 0.0
    data = sorted(values)
    pos = (len(data) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def mean(values: Iterable[float]) -> float | None:
    data = list(values)
    return sum(data) / len(data) if data else None
