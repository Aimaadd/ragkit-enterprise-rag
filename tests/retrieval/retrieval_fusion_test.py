import pytest

from ragkit.retrieval.fusion import rrf, rrf_detailed


def test_rrf_math_two_lists():
    fused = dict(rrf([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 63)


def test_rrf_orders_by_score_and_is_deterministic_on_ties():
    out = rrf([["a", "b"], ["b", "a"]])
    assert [i for i, _ in out] == ["a", "b"]  # equal score: best rank then first appearance
    out = rrf([["a", "x"], ["b", "x"]])
    assert [i for i, _ in out][0] == "x"


def test_rrf_n_lists_with_ranks_recorded():
    items = rrf_detailed([["a", "b"], ["c", "a"], ["a"]], k=10)
    a = next(i for i in items if i.id == "a")
    assert a.ranks == {0: 1, 1: 2, 2: 1}
    assert a.score == pytest.approx(1 / 11 + 1 / 12 + 1 / 11)
    assert items[0].id == "a"


def test_rrf_duplicates_in_a_list_count_once():
    out = dict(rrf([["a", "a", "b"]], k=60))
    assert out["a"] == pytest.approx(1 / 61)
    assert out["b"] == pytest.approx(1 / 62)  # renumbered after dedupe


def test_rrf_empty():
    assert rrf([]) == []
    assert rrf([[], []]) == []
