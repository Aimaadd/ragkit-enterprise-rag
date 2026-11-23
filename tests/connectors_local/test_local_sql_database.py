from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ragkit.connectors.sql_database import SqlDatabaseConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import EventKind


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "faq.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE faq (id INTEGER PRIMARY KEY, question TEXT, answer TEXT, category TEXT,"
        " groups TEXT, updated_at TEXT)"
    )
    conn.executemany(
        "INSERT INTO faq VALUES (?, ?, ?, ?, ?, ?)",
        [
            (1, "Comment poser des congés ?", "Via le portail RH.", "rh", "group:rh, group:all", "2024-01-01 10:00:00"),
            (2, "Où est la cantine ?", "Au rez-de-chaussée.", "vie", None, "2024-02-01 09:30:00"),
            (3, "Wifi invité", None, "it", "group:it", "2024-03-01 00:00:00"),
        ],
    )
    conn.commit()
    conn.close()
    return path


def make(make_config, db: Path, **options) -> SqlDatabaseConnector:
    base = {
        "url": f"sqlite:///{db}",
        "query": "SELECT * FROM faq",
        "id_column": "id",
        "title_column": "question",
        "content_columns": ["question", "answer"],
        "url_template": "https://crm/{id}?cat={category}",
    }
    return SqlDatabaseConnector(make_config("sql_database", options={**base, **options}))


def execute(db: Path, sql: str, *params) -> None:
    conn = sqlite3.connect(db)
    conn.execute(sql, params)
    conn.commit()
    conn.close()


async def test_full_listing_without_updated_column(make_config, collect, db: Path) -> None:
    connector = make(make_config, db, acl_column="groups", metadata_columns=["category"])
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"1", "2", "3"}
    assert not events[EventKind.SEEN]
    doc = events[EventKind.UPSERT]["1"].document
    assert doc.title == "Comment poser des congés ?"
    assert doc.mime_type == "text/markdown"
    assert doc.content.decode() == (
        "# Comment poser des congés ?\n\nquestion: Comment poser des congés ?\n\n"
        "answer: Via le portail RH."
    )
    assert doc.url == "https://crm/1?cat=rh"
    assert doc.acl == ["group:rh", "group:all"]
    assert doc.metadata == {"category": "rh"}
    assert doc.version == doc.content_hash()[:16]
    assert events[EventKind.UPSERT]["2"].document.acl == []
    # NULL columns are omitted from the rendering
    assert "answer" not in events[EventKind.UPSERT]["3"].document.content.decode()
    assert connector.next_cursor() is None
    await connector.aclose()


async def test_text_render_mode(make_config, collect, db: Path) -> None:
    connector = make(make_config, db, render="text", content_columns=["answer"])
    events = await collect(connector)
    assert events[EventKind.UPSERT]["1"].document.content == b"Via le portail RH."


async def test_full_listing_with_updated_at_seen(make_config, collect, db: Path) -> None:
    connector = make(make_config, db, updated_at_column="updated_at")
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"1", "2", "3"}
    cursor = connector.next_cursor()
    assert cursor == "2024-03-01T00:00:00"

    events = await collect(connector, cursor)
    assert not events[EventKind.UPSERT]
    assert set(events[EventKind.SEEN]) == {"1", "2", "3"}

    execute(db, "UPDATE faq SET answer = 'Nouveau', updated_at = '2024-04-01 08:00:00' WHERE id = 2")
    execute(db, "DELETE FROM faq WHERE id = 1")
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {"2"}
    assert set(events[EventKind.SEEN]) == {"3"}  # id 1 not listed -> pipeline deletes it
    assert connector.next_cursor() == "2024-04-01T08:00:00"


async def test_incremental_since_query(make_config, collect, db: Path) -> None:
    connector = make(
        make_config,
        db,
        query="SELECT * FROM faq WHERE updated_at >= :since",
        updated_at_column="updated_at",
    )
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"1", "2", "3"}
    cursor = connector.next_cursor()
    assert cursor == "2024-03-01T00:00:00"

    # `>=` returns the boundary row again; the others are SEEN (not even selected with content)
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {"3"}
    assert set(events[EventKind.SEEN]) == {"1", "2"}

    execute(db, "INSERT INTO faq VALUES (4, 'Nouvelle', 'Q', 'x', NULL, '2024-05-01 12:00:00')")
    execute(db, "DELETE FROM faq WHERE id = 2")
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {"3", "4"}
    assert set(events[EventKind.SEEN]) == {"1"}
    assert connector.next_cursor() == "2024-05-01T12:00:00"


async def test_bad_row_is_skipped_and_cursor_not_advanced(
    make_config, collect, db: Path, monkeypatch
) -> None:
    connector = make(make_config, db, updated_at_column="updated_at")
    original = SqlDatabaseConnector._document

    def flaky(self, row):
        if row["id"] == 2:
            raise ValueError("cannot render")
        return original(self, row)

    monkeypatch.setattr(SqlDatabaseConnector, "_document", flaky)
    events = await collect(connector, "2024-01-15T00:00:00")
    assert set(events[EventKind.UPSERT]) == {"3"}
    assert set(events[EventKind.SEEN]) == {"1"}
    assert connector.next_cursor() == "2024-01-15T00:00:00"  # row 2 is retried next time


async def test_rows_without_id_are_ignored(make_config, collect, db: Path) -> None:
    connector = make(
        make_config,
        db,
        query="SELECT * FROM faq UNION ALL SELECT '', 'Bad', 'x', 'x', NULL, '2024-06-01 00:00:00'",
    )
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"1", "2", "3"}


async def test_empty_title_falls_back(make_config, collect, db: Path) -> None:
    execute(db, "UPDATE faq SET question = '' WHERE id = 3")
    connector = make(make_config, db, content_columns=["answer", "category"])
    events = await collect(connector)
    assert events[EventKind.UPSERT]["3"].document.title == "test-sql_database 3"


async def test_healthcheck_and_query_errors(make_config, collect, db: Path, tmp_path: Path) -> None:
    assert await make(make_config, db).healthcheck()
    broken = make(make_config, db, query="SELECT * FROM missing_table")
    with pytest.raises(ConnectorError, match="query failed"):
        await collect(broken)
    bad_url = make(make_config, tmp_path / "nope" / "x.db")
    assert not await bad_url.healthcheck()


def test_option_validation(make_config, db: Path) -> None:
    with pytest.raises(ConnectorError, match="SELECT"):
        make(make_config, db, query="DELETE FROM faq")
    with pytest.raises(ConnectorError, match="invalid column"):
        make(make_config, db, id_column="id; DROP TABLE faq")
    with pytest.raises(ConnectorError, match="updated_at_column"):
        make(make_config, db, query="SELECT * FROM faq WHERE updated_at > :since")
    with pytest.raises(ConnectorError, match="content_columns"):
        make(make_config, db, content_columns=[])


async def test_async_driver_url(make_config, collect, db: Path) -> None:
    pytest.importorskip("aiosqlite")
    connector = SqlDatabaseConnector(
        make_config(
            "sql_database",
            options={
                "url": f"sqlite+aiosqlite:///{db}",
                "query": "SELECT * FROM faq",
                "id_column": "id",
                "content_columns": ["answer"],
            },
        )
    )
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"1", "2", "3"}
    await connector.aclose()
