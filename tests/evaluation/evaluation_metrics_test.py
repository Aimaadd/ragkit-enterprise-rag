from __future__ import annotations

import math

import pytest

from ragkit.evaluation import metrics as m


def test_recall_hit_mrr_ndcg_basic():
    ranked = ["a", "b", "c", "d"]
    assert m.recall_at_k(ranked, ["b", "z"], 3) == 0.5
    assert m.recall_at_k(ranked, ["d"], 3) == 0.0
    assert m.hit_rate(ranked, ["c", "z"], 3) == 1.0
    assert m.hit_rate(ranked, ["d"], 2) == 0.0
    assert m.reciprocal_rank(ranked, ["c"]) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(ranked, ["z"]) == 0.0
    assert m.reciprocal_rank(ranked, ["d"], k=3) == 0.0


def test_duplicates_count_once_at_first_rank():
    ranked = ["a", "a", "a", "b"]
    assert m.dedupe(ranked) == ["a", "b"]
    assert m.reciprocal_rank(ranked, ["b"]) == 0.5
    assert m.recall_at_k(ranked, ["a", "b"], 2) == 1.0


def test_ndcg():
    assert m.ndcg_at_k(["a", "b"], ["a"], 2) == 1.0
    assert m.ndcg_at_k(["x", "a"], ["a"], 2) == pytest.approx(1 / math.log2(3))
    both = m.ndcg_at_k(["a", "x", "b"], ["a", "b"], 3)
    assert both == pytest.approx((1 + 1 / 2) / (1 + 1 / math.log2(3)))
    assert m.ndcg_at_k(["a"], [], 3) == 0.0


def test_empty_expected_scores_zero():
    assert m.recall_at_k(["a"], [], 3) == 0.0
    assert m.hit_rate(["a"], [], 3) == 0.0


def test_no_answer_and_citations():
    assert m.no_answer_correct(False, False) and m.no_answer_correct(True, True)
    assert not m.no_answer_correct(False, True) and not m.no_answer_correct(True, False)
    assert m.citation_accuracy(["a"], ["a", "b"]) == 1.0
    assert m.citation_accuracy(["a", "x"], ["a"]) == 1.0  # at least one expected cited
    assert m.citation_accuracy(["x"], ["a"]) == 0.0
    assert m.citation_accuracy([], ["a"]) == 0.0
    assert m.citation_precision(["a", "x", "a"], ["a"]) == 0.5
    assert m.citation_precision([], ["a"]) == 0.0


def test_acl_leaks_cover_cited_and_retrieved():
    assert m.acl_leaks(["hr.md"], cited=[], retrieved=["a", "b"]) == []
    assert m.acl_leaks(["hr.md"], cited=["hr.md"]) == ["hr.md"]
    assert m.acl_leaks(["hr.md"], retrieved=["a", "hr.md"]) == ["hr.md"]
    assert m.acl_leaks([], cited=["x"]) == []


def test_percentile_and_mean():
    assert m.percentile([], 95) == 0.0
    assert m.percentile([10], 95) == 10
    assert m.percentile([1, 2, 3, 4], 50) == 2.5
    assert m.percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert m.mean([]) is None
    assert m.mean([1, 3]) == 2
