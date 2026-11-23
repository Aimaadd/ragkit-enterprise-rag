"""ObjectStore contract suite (memory, local, s3 with a stubbed boto3 client)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from ragkit.core.config import ComponentConfig
from ragkit.core.interfaces import ObjectStore
from ragkit.core.registry import create
from ragkit.storage.errors import InvalidKeyError, ObjectNotFoundError, StorageError
from ragkit.storage.objects.local import LocalObjectStore
from ragkit.storage.objects.memory import MemoryObjectStore
from ragkit.storage.objects.s3 import S3ObjectStore


class _Body:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


class FakeS3Client:
    """Just enough of the boto3 S3 client; raises botocore-style ClientErrors."""

    def __init__(self, buckets: set[str] | None = None):
        self.buckets = buckets if buckets is not None else {"bkt"}
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.created: list[dict[str, Any]] = []

    def _error(self, code: str) -> Exception:
        from botocore.exceptions import ClientError

        return ClientError({"Error": {"Code": code, "Message": code}}, "op")

    def head_bucket(self, Bucket: str) -> dict:
        if Bucket not in self.buckets:
            raise self._error("404")
        return {}

    def create_bucket(self, **kw: Any) -> None:
        self.created.append(kw)
        self.buckets.add(kw["Bucket"])

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kw: Any) -> dict:
        self.objects[(Bucket, Key)] = {"Body": Body, **kw}
        return {}

    def get_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise self._error("NoSuchKey")
        return {"Body": _Body(self.objects[(Bucket, Key)]["Body"])}

    def head_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise self._error("404")
        return {}

    def delete_object(self, Bucket: str, Key: str) -> dict:
        self.objects.pop((Bucket, Key), None)
        return {}


@pytest.fixture(params=["memory", "local", "s3"])
async def objects(request, tmp_path: Path) -> AsyncIterator[ObjectStore]:
    if request.param == "memory":
        store: ObjectStore = MemoryObjectStore()
    elif request.param == "local":
        store = LocalObjectStore(path=tmp_path / "objects")
    else:
        store = S3ObjectStore(bucket="bkt", prefix="raw/")
        store._client = FakeS3Client()  # type: ignore[attr-defined]
    await store.startup()
    yield store
    await store.aclose()


async def test_put_get_exists_delete(objects: ObjectStore):
    assert not await objects.exists("a/b/c.txt")
    assert await objects.put("a/b/c.txt", b"hello", "text/plain") == "a/b/c.txt"
    assert await objects.exists("a/b/c.txt")
    assert await objects.get("a/b/c.txt") == b"hello"
    await objects.put("a/b/c.txt", b"v2")
    assert await objects.get("a/b/c.txt") == b"v2"
    assert await objects.put("top", b"") == "top"
    assert await objects.get("top") == b""
    await objects.delete("a/b/c.txt")
    assert not await objects.exists("a/b/c.txt")
    await objects.delete("a/b/c.txt")  # idempotent
    await objects.delete("never/existed")


async def test_get_missing_raises(objects: ObjectStore):
    with pytest.raises(ObjectNotFoundError):
        await objects.get("missing/key")


async def test_binary_and_unicode_keys(objects: ObjectStore):
    data = bytes(range(256)) * 10
    await objects.put("dossier/é à ü/file 1.bin", data)
    assert await objects.get("dossier/é à ü/file 1.bin") == data


@pytest.mark.parametrize(
    "key", ["", "/abs", "../x", "a/../../x", "a//b", "a/./b", "a\\b", "a/b/", "x\x00y", ".."]
)
async def test_invalid_keys_rejected(objects: ObjectStore, key: str):
    for op in (
        objects.put(key, b"x"),
        objects.get(key),
        objects.delete(key),
        objects.exists(key),
    ):
        with pytest.raises(InvalidKeyError):
            await op


async def test_healthcheck(objects: ObjectStore):
    assert await objects.healthcheck()


# --------------------------------------------------------------------------- local


async def test_local_stays_inside_root_even_with_symlinks(tmp_path: Path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_bytes(b"s")
    store = LocalObjectStore(path=root)
    await store.startup()
    os.symlink(outside, root / "link")
    with pytest.raises(InvalidKeyError):
        await store.get("link/secret")
    with pytest.raises(InvalidKeyError):
        await store.put("link/new", b"x")
    assert not (outside / "new").exists()


async def test_local_writes_are_atomic_and_leave_no_temp_files(tmp_path: Path):
    store = LocalObjectStore(path=tmp_path)
    await store.startup()
    await asyncio.gather(*(store.put("k/obj", bytes([i]) * 100_000) for i in range(10)))
    content = await store.get("k/obj")
    assert len(content) == 100_000 and len(set(content)) == 1  # never a mix of two writers
    assert [p.name for p in (tmp_path / "k").iterdir()] == ["obj"]


async def test_local_get_on_directory_is_not_found(tmp_path: Path):
    store = LocalObjectStore(path=tmp_path)
    await store.put("d/f", b"x")
    with pytest.raises(ObjectNotFoundError):
        await store.get("d")
    assert not await store.exists("d")


def test_registry_builds_local_from_yaml_options(tmp_path: Path):
    store = create("object_store", ComponentConfig(type="local", options={"path": str(tmp_path)}))
    assert isinstance(store, LocalObjectStore)
    assert store.root == tmp_path.resolve()


# --------------------------------------------------------------------------- s3


async def test_s3_prefix_and_options_applied():
    client = FakeS3Client()
    store = S3ObjectStore(
        bucket="bkt", prefix="/raw/", server_side_encryption="aws:kms", kms_key_id="key-1"
    )
    store._client = client  # type: ignore[assignment]
    await store.put("a/b", b"x", "text/plain")
    stored = client.objects[("bkt", "raw/a/b")]
    assert stored["ContentType"] == "text/plain"
    assert stored["ServerSideEncryption"] == "aws:kms"
    assert stored["SSEKMSKeyId"] == "key-1"


async def test_s3_without_prefix_and_sse_aes():
    client = FakeS3Client()
    store = S3ObjectStore(bucket="bkt", server_side_encryption="AES256", kms_key_id="ignored")
    store._client = client  # type: ignore[assignment]
    await store.put("k", b"x")
    stored = client.objects[("bkt", "k")]
    assert stored["ServerSideEncryption"] == "AES256"
    assert "SSEKMSKeyId" not in stored and "ContentType" not in stored


async def test_s3_create_bucket_if_missing():
    client = FakeS3Client(buckets=set())
    store = S3ObjectStore(bucket="new", create_bucket_if_missing=True, region="eu-west-3")
    store._client = client  # type: ignore[assignment]
    await store.startup()
    assert client.created == [
        {"Bucket": "new", "CreateBucketConfiguration": {"LocationConstraint": "eu-west-3"}}
    ]
    await store.startup()  # now exists: nothing more to create
    assert len(client.created) == 1


async def test_s3_missing_bucket_not_created_by_default():
    client = FakeS3Client(buckets=set())
    store = S3ObjectStore(bucket="nope")
    store._client = client  # type: ignore[assignment]
    await store.startup()
    assert client.created == []


async def test_s3_requires_startup():
    with pytest.raises(StorageError):
        await S3ObjectStore(bucket="b").put("k", b"x")


def test_s3_builds_a_real_client_lazily():
    pytest.importorskip("boto3")
    store = S3ObjectStore(
        bucket="b",
        endpoint_url="http://localhost:9000",
        access_key="a",
        secret_key="s",
        region="us-east-1",
    )
    client = store._make_client()
    assert client.meta.endpoint_url == "http://localhost:9000"
    assert client.meta.config.s3["addressing_style"] == "path"
