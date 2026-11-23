from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from ragkit.connectors.filesystem import FilesystemConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import DocumentStatus, EventKind
from ragkit.core.registry import create_connector

OLD = 1_000_000_000  # 2001: far older than any sync start


def write(path: Path, text: str = "content", mtime: float = OLD) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (mtime, mtime))
    return path


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    write(tmp_path / "readme.md", "# Guide d'accueil\n\nBonjour")
    write(tmp_path / "hr" / "politique_conges.txt", "15 jours")
    write(tmp_path / "hr" / "private" / "salaires.txt", "secret")
    write(tmp_path / "hr" / "private" / "_acl.yaml", "principals: [group:hr, user:boss]")
    write(tmp_path / "hr" / "_acl.yaml", "principals: [group:employees]")
    write(tmp_path / ".hidden" / "x.txt")
    write(tmp_path / ".dotfile")
    write(tmp_path / "data.json", "{}")
    return tmp_path


def make(make_config, root: Path, **options) -> FilesystemConnector:
    return FilesystemConnector(make_config("filesystem", options={"path": str(root), **options}))


async def test_full_sync_infers_fields(make_config, collect, tree: Path) -> None:
    connector = make(make_config, tree)
    events = await collect(connector)
    upserts = events[EventKind.UPSERT]
    assert set(upserts) == {
        "readme.md", "data.json", "hr/politique_conges.txt", "hr/private/salaires.txt",
    }  # fmt: skip
    assert not events[EventKind.SEEN]
    doc = upserts["readme.md"].document
    assert doc is not None
    assert doc.title == "Guide d'accueil"
    assert doc.mime_type == "text/markdown"
    assert doc.filename == "readme.md"
    assert doc.url == (tree / "readme.md").resolve().as_uri()
    assert doc.content == b"# Guide d'accueil\n\nBonjour"
    assert doc.version == doc.content_hash()[:16]
    assert doc.source_system == "filesystem"
    assert doc.acl == []
    assert doc.source_updated_at is not None and doc.source_updated_at.year == 2001
    other = upserts["hr/politique_conges.txt"].document
    assert other is not None and other.title == "Politique conges"
    assert upserts["readme.md"].connector == "test-filesystem"
    assert connector.next_cursor() is not None
    assert not FilesystemConnector.emits_deletes


async def test_acl_files_nearest_wins(make_config, collect, tree: Path) -> None:
    events = await collect(make(make_config, tree))
    docs = {k: e.document for k, e in events[EventKind.UPSERT].items()}
    assert docs["hr/politique_conges.txt"].acl == ["group:employees"]
    assert docs["hr/private/salaires.txt"].acl == ["group:hr", "user:boss"]
    assert docs["readme.md"].acl == []


async def test_acl_applies_recursively(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "a" / "_acl.yaml", "principals: [g]")
    write(tmp_path / "a" / "b" / "c" / "deep.txt")
    events = await collect(make(make_config, tmp_path))
    assert events[EventKind.UPSERT]["a/b/c/deep.txt"].document.acl == ["g"]


async def test_meta_sidecar_overrides(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "docs" / "_acl.yaml", "principals: [group:all]")
    write(tmp_path / "docs" / "policy.pdf", "%PDF fake")
    write(
        tmp_path / "docs" / "policy.pdf.meta.yaml",
        """
title: Politique voyage
version: "v3"
status: obsolete
valid_from: 2023-01-01
valid_to: "2024-12-31"
owner: rh@example.com
language: fr
acl: [group:managers]
metadata: {category: rh, tags: [a, b]}
""",
    )
    events = await collect(
        make(make_config, tmp_path), None
    )
    assert set(events[EventKind.UPSERT]) == {"docs/policy.pdf"}  # sidecars are not documents
    doc = events[EventKind.UPSERT]["docs/policy.pdf"].document
    assert doc.title == "Politique voyage"
    assert doc.version == "v3"
    assert doc.status == DocumentStatus.OBSOLETE
    assert doc.valid_from.isoformat() == "2023-01-01"
    assert doc.valid_to.isoformat() == "2024-12-31"
    assert doc.owner == "rh@example.com"
    assert doc.language == "fr"
    assert doc.acl == ["group:managers"]  # sidecar beats _acl.yaml
    assert doc.metadata["category"] == "rh"
    assert doc.metadata["tags"] == ["a", "b"]
    assert doc.mime_type == "application/pdf"


async def test_config_metadata_and_default_acl_untouched(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "a.txt")
    config = make_config(
        "filesystem",
        options={"path": str(tmp_path)},
        metadata={"team": "x"},
        default_acl=["group:z"],
    )
    events = await collect(FilesystemConnector(config))
    doc = events[EventKind.UPSERT]["a.txt"].document
    assert doc.metadata["team"] == "x"
    assert doc.acl == []  # empty -> pipeline falls back to config.default_acl


async def test_incremental_seen_and_upsert(make_config, collect, tree: Path) -> None:
    connector = make(make_config, tree)
    await collect(connector)
    cursor = connector.next_cursor()

    events = await collect(connector, cursor)
    assert not events[EventKind.UPSERT]
    assert len(events[EventKind.SEEN]) == 4

    future = time.time() + 100
    os.utime(tree / "readme.md", (future, future))
    write(tree / "new.txt", "fresh", mtime=future)
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {"readme.md", "new.txt"}
    assert set(events[EventKind.SEEN]) == {
        "data.json", "hr/politique_conges.txt", "hr/private/salaires.txt",
    }  # fmt: skip


async def test_deleted_files_are_not_listed(make_config, collect, tree: Path) -> None:
    connector = make(make_config, tree)
    await collect(connector)
    (tree / "data.json").unlink()
    events = await collect(connector, connector.next_cursor())
    listed = set(events[EventKind.SEEN]) | set(events[EventKind.UPSERT])
    assert "data.json" not in listed


async def test_meta_sidecar_change_triggers_upsert(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "a.txt")
    write(tmp_path / "b.txt")
    connector = make(make_config, tmp_path)
    await collect(connector)
    cursor = connector.next_cursor()

    future = time.time() + 100
    write(tmp_path / "a.txt.meta.yaml", "title: Renamed", mtime=future)
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {"a.txt"}
    assert events[EventKind.UPSERT]["a.txt"].document.title == "Renamed"
    assert set(events[EventKind.SEEN]) == {"b.txt"}


async def test_acl_file_change_triggers_upsert_of_affected_files(
    make_config, collect, tree: Path
) -> None:
    connector = make(make_config, tree)
    await collect(connector)
    cursor = connector.next_cursor()
    future = time.time() + 100
    write(tree / "hr" / "_acl.yaml", "principals: [group:everyone]", mtime=future)
    events = await collect(connector, cursor)
    # private/ has its own _acl.yaml (nearest wins) -> unaffected
    assert set(events[EventKind.UPSERT]) == {"hr/politique_conges.txt"}
    assert events[EventKind.UPSERT]["hr/politique_conges.txt"].document.acl == ["group:everyone"]


async def test_include_exclude(make_config, collect, tree: Path) -> None:
    events = await collect(
        make(make_config, tree, include=["**/*.txt"], exclude=["hr/private/**", "**/.*/**"])
    )
    assert set(events[EventKind.UPSERT]) == {"hr/politique_conges.txt"}


async def test_custom_exclude_keeps_sidecars_out(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "a.txt")
    write(tmp_path / "a.txt.meta.yaml", "title: T")
    write(tmp_path / "_acl.yaml", "principals: [x]")
    write(tmp_path / ".env", "SECRET")
    events = await collect(make(make_config, tmp_path, exclude=[]))
    assert set(events[EventKind.UPSERT]) == {"a.txt", ".env"}


async def test_max_file_mb(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "small.txt", "x")
    write(tmp_path / "big.txt", "x" * 20_000)
    events = await collect(make(make_config, tmp_path, max_file_mb=0.01))
    assert set(events[EventKind.UPSERT]) == {"small.txt"}


async def test_symlinks(make_config, collect, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    write(outside / "ext.txt")
    root = tmp_path / "root"
    write(root / "a.txt")
    (root / "link.txt").symlink_to(outside / "ext.txt")
    (root / "linkdir").symlink_to(outside, target_is_directory=True)
    events = await collect(make(make_config, root))
    assert set(events[EventKind.UPSERT]) == {"a.txt"}
    events = await collect(make(make_config, root, follow_symlinks=True))
    assert set(events[EventKind.UPSERT]) == {"a.txt", "link.txt", "linkdir/ext.txt"}


async def test_invalid_acl_file_fails_closed(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "ok.txt")
    write(tmp_path / "locked" / "_acl.yaml", "principals: [unterminated")
    write(tmp_path / "locked" / "a.txt")
    write(tmp_path / "locked" / "sub" / "b.txt")
    events = await collect(make(make_config, tmp_path))
    assert set(events[EventKind.UPSERT]) == {"ok.txt"}


async def test_invalid_sidecar_skips_only_that_file(make_config, collect, tmp_path: Path) -> None:
    write(tmp_path / "a.txt")
    write(tmp_path / "a.txt.meta.yaml", "status: nonsense")
    write(tmp_path / "b.txt")
    events = await collect(make(make_config, tmp_path))
    assert set(events[EventKind.UPSERT]) == {"b.txt"}


async def test_unreadable_file_does_not_abort_and_is_retried(
    make_config, collect, tmp_path: Path, monkeypatch
) -> None:
    write(tmp_path / "a.txt")
    write(tmp_path / "b.txt")
    original = Path.read_bytes

    def flaky(self: Path) -> bytes:
        if self.name == "a.txt":
            raise PermissionError("denied")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    connector = make(make_config, tmp_path)
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"b.txt"}
    assert "a.txt" in events[EventKind.SEEN]  # existing version is kept, not deleted
    monkeypatch.undo()
    # cursor must not move past the failed file so that it is retried
    events = await collect(connector, connector.next_cursor())
    assert "a.txt" in events[EventKind.UPSERT]


async def test_healthcheck_and_bad_config(make_config, tmp_path: Path) -> None:
    assert await make(make_config, tmp_path).healthcheck()
    assert not await make(make_config, tmp_path / "missing").healthcheck()
    with pytest.raises(ConnectorError, match="path"):
        FilesystemConnector(make_config("filesystem", options={}))
    with pytest.raises(ConnectorError, match="unexpected|Extra"):
        FilesystemConnector(make_config("filesystem", options={"path": ".", "bogus": 1}))
    with pytest.raises(ConnectorError, match="not a directory"):
        await make(make_config, tmp_path / "missing").sync().__anext__()


def test_registry_creates_connector(make_config, tmp_path: Path) -> None:
    connector = create_connector(make_config("filesystem", options={"path": str(tmp_path)}))
    assert isinstance(connector, FilesystemConnector)
    assert connector.registry_name == "filesystem"
