"""Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field


@dataclass(slots=True)
class FusedItem:
    id: Hashable
    score: float
    ranks: dict[int, int] = field(default_factory=dict)  # list index -> 1-based rank

    @property
    def best_rank(self) -> int:
        return min(self.ranks.values())


def rrf_detailed(rank_lists: Sequence[Sequence[Hashable]], k: int = 60) -> list[FusedItem]:
    """Fuse N ranked id lists: ``score(d) = sum_i 1 / (k + rank_i(d))`` (ranks are 1-based).

    Duplicates inside one list count once (first occurrence). Ties are broken by best rank
    then by first appearance, so the output is deterministic.
    """
    items: dict[Hashable, FusedItem] = {}
    for list_index, ids in enumerate(rank_lists):
        rank = 0
        for id_ in ids:
            item = items.setdefault(id_, FusedItem(id_, 0.0))
            if list_index in item.ranks:
                continue
            rank += 1
            item.ranks[list_index] = rank
            item.score += 1.0 / (k + rank)
    return sorted(items.values(), key=lambda it: (-round(it.score, 12), it.best_rank))


def rrf(rank_lists: Sequence[Sequence[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    """Return ``[(id, fused_score)]`` sorted by decreasing score."""
    return [(it.id, it.score) for it in rrf_detailed(rank_lists, k)]
