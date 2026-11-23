from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from ragkit.connectors.s3 import S3Connector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import EventKind


@dataclass
class Obj:
    data: bytes = b"hello"
    etag: str = '"abc123"'
    modified: datetime = datetime(2024, 1, 1, tzinfo=UTC)
    metadata: dict[str, str] = field(default_factory=dict)
    content_type: str = "binary/octet-stream"


class FakeS3:
    def __init__(self, objects: dict[str, Obj]):
        self.objects = objects
        self.fetched: list[str] = []
        self.fail: set[str] = set()

    def get_paginator(self, name: str) -> Any:
        assert name == "list_objects_v2"
        outer = self

        class Paginator:
            def paginate(self, Bucket: str, Prefix: str = ""):  # noqa: N803
                keys = sorted(k for k in outer.objects if k.startswith(Prefix))
                for i in range(0, max(len(keys), 1), 2):  # 2 keys per page
                    yield {
                        "Contents": [
                            {
                                "Key": k,
                                "ETag": outer.objects[k].etag,
                                "LastModified": outer.objects[k].modified,
                                "Size": len(outer.objects[k].data),
                            }
                            for k in keys[i : i + 2]
                        ]
                    }

        return Paginator()

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        if Key in self.fail:
            raise OSError("boom")
        self.fetched.append(Key)
        obj = self.objects[Key]
        return {
            "Body": io.BytesIO(obj.data),
            "Metadata": obj.metadata,
            "ContentType": obj.content_type,
        }

    def head_bucket(self, Bucket: str) -> dict[str, Any]:  # noqa: N803
        return {}


def make(make_config, monkeypatch, objects: dict[str, Obj], **options) -> tuple[S3Connector, FakeS3]:
    fake = FakeS3(objects)
    monkeypatch.setattr(S3Connector, "_make_client", lambda self: fake)
    config = make_config("s3", options={"bucket": "b", **options})
    return S3Connector(config), fake


async def test_full_sync(make_config, collect, monkeypatch) -> None:
    objects = {
        "docs/guide.md": Obj(b"# Mon guide\n", etag='"e1"'),
        "docs/sub/report.pdf": Obj(b"%PDF", etag='"e2"'),
        "docs/folder/": Obj(b""),
        "docs/blob": Obj(b"x", content_type="text/csv; charset=utf-8"),
        "other/skipped.txt": Obj(b"no"),
    }
    connector, _ = make(make_config, monkeypatch, objects, prefix="docs/")
    events = await collect(connector)
    upserts = events[EventKind.UPSERT]
    assert set(upserts) == {"docs/guide.md", "docs/sub/report.pdf", "docs/blob"}
    md = upserts["docs/guide.md"].document
    assert md.title == "Mon guide"
    assert md.version == "e1"
    assert md.url == "s3://b/docs/guide.md"
    assert md.mime_type == "text/markdown"
    assert md.filename == "guide.md"
    assert md.source_updated_at == datetime(2024, 1, 1, tzinfo=UTC)
    assert md.metadata["bucket"] == "b"
    assert upserts["docs/sub/report.pdf"].document.mime_type == "application/pdf"
    assert upserts["docs/blob"].document.mime_type == "text/csv"  # from ContentType
    assert connector.next_cursor()
    assert not S3Connector.emits_deletes


async def test_incremental_seen(make_config, collect, monkeypatch) -> None:
    objects = {"a.txt": Obj(b"a"), "b.txt": Obj(b"b"), "c.txt": Obj(b"c")}
    connector, fake = make(make_config, monkeypatch, objects)
    await collect(connector)
    cursor = connector.next_cursor()
    fake.fetched.clear()

    objects["b.txt"].modified = datetime.now(UTC) + timedelta(minutes=5)
    objects["d.txt"] = Obj(b"d", modified=datetime.now(UTC) + timedelta(minutes=5))
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {"b.txt", "d.txt"}
    assert set(events[EventKind.SEEN]) == {"a.txt", "c.txt"}
    assert sorted(fake.fetched) == ["b.txt", "d.txt"]  # SEEN objects are not downloaded

    del objects["a.txt"]
    events = await collect(connector, cursor)
    assert "a.txt" not in events[EventKind.SEEN] | events[EventKind.UPSERT]


async def test_recent_objects_inside_safety_margin_are_reprocessed(
    make_config, collect, monkeypatch
) -> None:
    connector, _ = make(make_config, monkeypatch, {"a.txt": Obj(b"a")})
    await collect(connector)
    cursor = connector.next_cursor()
    # S3 timestamps have 1s resolution: an object written during the previous sync start
    # second must still be picked up
    objects = connector.client.objects
    objects["late.txt"] = Obj(b"late", modified=datetime.now(UTC) - timedelta(seconds=1))
    events = await collect(connector, cursor)
    assert "late.txt" in events[EventKind.UPSERT]


async def test_include_exclude_relative_to_prefix(make_config, collect, monkeypatch) -> None:
    objects = {
        "p/a.md": Obj(),
        "p/a.txt": Obj(),
        "p/tmp/b.md": Obj(),
    }
    connector, _ = make(
        make_config, monkeypatch, objects, prefix="p/", include=["*.md"], exclude=["tmp/**"]
    )
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"p/a.md"}


async def test_acl_metadata_key(make_config, collect, monkeypatch) -> None:
    objects = {
        "a.txt": Obj(metadata={"acl": "group:hr, user:bob"}),
        "b.txt": Obj(),
    }
    connector, _ = make(make_config, monkeypatch, objects, acl_metadata_key="ACL")
    events = await collect(connector)
    assert events[EventKind.UPSERT]["a.txt"].document.acl == ["group:hr", "user:bob"]
    assert events[EventKind.UPSERT]["b.txt"].document.acl == []


async def test_fetch_failure_does_not_abort_and_is_retried(
    make_config, collect, monkeypatch
) -> None:
    objects = {"a.txt": Obj(), "b.txt": Obj()}
    connector, fake = make(make_config, monkeypatch, objects)
    fake.fail.add("a.txt")
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"b.txt"}
    assert "a.txt" in events[EventKind.SEEN]
    fake.fail.clear()
    events = await collect(connector, connector.next_cursor())
    assert "a.txt" in events[EventKind.UPSERT]


async def test_max_file_mb(make_config, collect, monkeypatch) -> None:
    objects = {"small.txt": Obj(b"x"), "big.txt": Obj(b"x" * 20_000)}
    connector, _ = make(make_config, monkeypatch, objects, max_file_mb=0.01)
    events = await collect(connector)
    assert set(events[EventKind.UPSERT]) == {"small.txt"}


async def test_listing_error_is_connector_error(make_config, collect, monkeypatch) -> None:
    class Failing(FakeS3):
        def get_paginator(self, name: str) -> Any:
            class Paginator:
                def paginate(self, **kwargs: Any):
                    raise OSError("AccessDenied")

            return Paginator()

    monkeypatch.setattr(S3Connector, "_make_client", lambda self: Failing({}))
    with pytest.raises(ConnectorError, match="AccessDenied"):
        await collect(S3Connector(make_config("s3", options={"bucket": "b"})))


async def test_healthcheck(make_config, monkeypatch) -> None:
    connector, fake = make(make_config, monkeypatch, {})
    assert await connector.healthcheck()

    def boom(Bucket: str) -> None:  # noqa: N803
        raise OSError("404")

    fake.head_bucket = boom  # type: ignore[method-assign]
    assert not await connector.healthcheck()


def test_options_validation(make_config) -> None:
    with pytest.raises(ConnectorError, match="bucket"):
        S3Connector(make_config("s3", options={}))
    with pytest.raises(ConnectorError, match="together"):
        S3Connector(make_config("s3", options={"bucket": "b", "access_key": "k"}))


def test_make_client_builds_boto3_client(make_config) -> None:
    pytest.importorskip("boto3")
    connector = S3Connector(
        make_config(
            "s3",
            options={
                "bucket": "b",
                "endpoint_url": "http://minio.local:9000",
                "region": "us-east-1",
                "access_key": "ak",
                "secret_key": "sk",
            },
        )
    )
    client = connector.client  # no network call at construction
    assert client.meta.endpoint_url == "http://minio.local:9000"
    assert client.meta.region_name == "us-east-1"
