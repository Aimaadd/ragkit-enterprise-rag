from __future__ import annotations

import pytest

from ragkit.connectors._common import (
    GlobFilter,
    decode_json_cursor,
    decode_ts,
    derive_title,
    encode_json_cursor,
    encode_ts,
    guess_mime,
    humanize,
    parse_date,
    split_principals,
)
from ragkit.core.models import utcnow


@pytest.mark.parametrize(
    ("name", "mime"),
    [
        ("a.md", "text/markdown"),
        ("a.DOCX", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("a.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("a.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        ("mail.eml", "message/rfc822"),
        ("a.pdf", "application/pdf"),
        ("a.unknownext", "application/octet-stream"),
    ],
)
def test_guess_mime(name: str, mime: str) -> None:
    assert guess_mime(name) == mime


def test_timestamp_cursor_roundtrip() -> None:
    now = utcnow()
    assert decode_ts(encode_ts(now)) == now
    assert decode_ts(None) is None
    assert decode_ts("garbage") is None


def test_json_cursor_roundtrip() -> None:
    assert decode_json_cursor(encode_json_cursor({"a": 1})) == {"a": 1}
    assert decode_json_cursor("not json") == {}
    assert decode_json_cursor("[1]") == {}
    assert decode_json_cursor(None) == {}


def test_glob_semantics() -> None:
    f = GlobFilter(["**/*.md", "docs/**"], ["**/draft/**", "*.tmp"])
    assert f.matches("a.md")
    assert f.matches("x/y/a.md")
    assert f.matches("docs/sub/file.bin")
    assert not f.matches("x/draft/a.md")
    assert not f.matches("docs/a.tmp")  # basename-only pattern matches at any depth
    assert not f.matches("other/file.bin")


def test_glob_single_star_does_not_cross_dirs() -> None:
    f = GlobFilter(["docs/*.md"])
    assert f.matches("docs/a.md")
    assert not f.matches("docs/sub/a.md")


def test_prune_dir() -> None:
    f = GlobFilter(exclude=["**/.*/**", "build/**"])
    assert f.prune_dir(".git")
    assert f.prune_dir("a/.hidden")
    assert f.prune_dir("build")
    assert not f.prune_dir("src")


def test_titles() -> None:
    assert humanize("politique_conges-2024") == "Politique conges 2024"
    md = b"intro\n```\n# not a title\n```\n# Real title #\n"
    assert derive_title("x/notes.md", md) == "Real title"
    assert derive_title("x/notes.md", b"no heading") == "Notes"
    assert derive_title("x/guide_rh.txt", b"# heading") == "Guide rh"


def test_parse_date_and_principals() -> None:
    assert parse_date("2024-03-01").isoformat() == "2024-03-01"
    assert parse_date(None) is None
    with pytest.raises(ValueError):
        parse_date("not-a-date")
    assert split_principals("a, b,,a") == ["a", "b"]
    assert split_principals(["x", " y "]) == ["x", "y"]
    assert split_principals(None) == []
