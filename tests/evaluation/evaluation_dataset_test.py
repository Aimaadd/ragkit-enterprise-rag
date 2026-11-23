from __future__ import annotations

from pathlib import Path

import pytest

from ragkit.evaluation.dataset import (
    DatasetError,
    EvalItem,
    check_sources_exist,
    load_dataset,
    parse_dataset,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evaluation" / "datasets" / "reference.jsonl"


def test_reference_dataset_is_valid_and_tied_to_samples():
    items = load_dataset(DATASET)
    assert len(items) >= 30
    assert check_sources_exist(items, ROOT / "samples") == []


def test_reference_dataset_covers_required_scenarios():
    items = load_dataset(DATASET)
    cats = {i.category for i in items}
    assert {"acronym", "product_code", "obsolete_version", "unanswerable", "acl_leak", "acl_allowed"} <= cats
    assert any(not i.answerable for i in items)
    assert any("PRD-1042" in i.question for i in items)
    # ACL pairs: public asks -> refused + forbidden doc; rh asks the same -> answerable
    leaks = [i for i in items if i.category == "acl_leak"]
    allowed = [i for i in items if i.category == "acl_allowed"]
    assert all(not i.answerable and i.must_not_cite and i.user_groups == ["public"] for i in leaks)
    assert all(i.answerable and i.user_groups == ["rh"] for i in allowed)
    assert {i.question for i in leaks} & {i.question for i in allowed}
    obsolete = [i for i in items if i.category == "obsolete_version"]
    assert obsolete and all("procedures/archives/remboursement-frais-v2.md" in i.must_not_cite for i in obsolete)
    assert all(
        "procedures/archives/remboursement-frais-v2.md" not in i.expected_source_ids for i in items
    )


def test_defaults_and_string_sources():
    item = EvalItem.model_validate(
        {"id": "a", "question": "q", "expected_sources": ["x.md"], "answerable": True}
    )
    assert item.user_groups == ["public"]
    assert item.expected_source_ids == ["x.md"]
    assert item.difficulty == "medium"


@pytest.mark.parametrize(
    "line",
    [
        '{"id": "a", "question": "q"}',  # answerable without sources
        '{"id": "a", "question": "q", "answerable": false, "expected_sources": ["x.md"]}',
        '{"id": "a", "question": "q", "expected_sources": ["x.md"], "must_not_cite": ["x.md"]}',
        '{"id": "a", "question": "q", "expected_sources": ["x.md"], "unknown": 1}',
        "not json",
    ],
)
def test_invalid_lines_are_rejected(line):
    with pytest.raises(DatasetError):
        parse_dataset(line)


def test_duplicate_ids_empty_and_comments():
    ok = '{"id": "a", "question": "q", "answerable": false}'
    with pytest.raises(DatasetError, match="duplicate"):
        parse_dataset(f"{ok}\n{ok}")
    with pytest.raises(DatasetError, match="empty"):
        parse_dataset("# nothing\n\n")
    assert len(parse_dataset(f"# comment\n\n{ok}\n")) == 1


def test_missing_file(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.jsonl")


def test_check_sources_exist_reports_missing(tmp_path):
    items = parse_dataset('{"id": "a", "question": "q", "expected_sources": ["gone.md"]}')
    assert "gone.md" in check_sources_exist(items, tmp_path)[0]
