"""S3 / MinIO object store (boto3 in worker threads)."""

from __future__ import annotations

import asyncio
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.interfaces import ObjectStore
from ragkit.core.registry import register
from ragkit.storage.errors import ObjectNotFoundError, StorageError
from ragkit.storage.objects._keys import normalize_key

_MISSING_CODES = {"404", "NoSuchKey", "NotFound", "NoSuchBucket"}


def _error_code(exc: Exception) -> str | None:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        return str(response.get("Error", {}).get("Code"))
    return None


@register("object_store", "s3")
class S3ObjectStore(ObjectStore):
    """Objects in an S3-compatible bucket.

    Options: ``bucket`` (required), ``prefix`` (key prefix inside the bucket), ``endpoint_url``
    (MinIO: path-style addressing is then used), ``region``, ``access_key`` / ``secret_key``
    (default: the standard AWS credential chain), ``create_bucket_if_missing`` (false),
    ``server_side_encryption`` (e.g. ``AES256`` or ``aws:kms``) and ``kms_key_id``.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        endpoint_url: str | None = None,
        region: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        create_bucket_if_missing: bool = False,
        server_side_encryption: str | None = None,
        kms_key_id: str | None = None,
    ):
        self._bucket = bucket
        self._prefix = prefix.strip("/")
        self._endpoint_url = endpoint_url
        self._region = region
        self._access_key = access_key
        self._secret_key = secret_key
        self._create_bucket = create_bucket_if_missing
        self._sse = server_side_encryption
        self._kms_key_id = kms_key_id
        self._client: Any = None

    def _make_client(self) -> Any:
        boto3 = optional_import("boto3", "s3")
        botocore_config = optional_import("botocore.config", "s3")
        kwargs: dict[str, Any] = {}
        if self._endpoint_url:
            kwargs["endpoint_url"] = self._endpoint_url
            kwargs["config"] = botocore_config.Config(s3={"addressing_style": "path"})
        if self._region:
            kwargs["region_name"] = self._region
        if self._access_key and self._secret_key:
            kwargs["aws_access_key_id"] = self._access_key
            kwargs["aws_secret_access_key"] = self._secret_key
        return boto3.client("s3", **kwargs)

    async def startup(self) -> None:
        if self._client is None:
            self._client = await asyncio.to_thread(self._make_client)
        if self._create_bucket:
            await asyncio.to_thread(self._ensure_bucket)

    def _ensure_bucket(self) -> None:
        try:
            self._client.head_bucket(Bucket=self._bucket)
            return
        except Exception as exc:
            if _error_code(exc) not in _MISSING_CODES:
                raise
        args: dict[str, Any] = {"Bucket": self._bucket}
        if self._region and self._region != "us-east-1" and not self._endpoint_url:
            args["CreateBucketConfiguration"] = {"LocationConstraint": self._region}
        self._client.create_bucket(**args)

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None and hasattr(client, "close"):
            await asyncio.to_thread(client.close)

    async def healthcheck(self) -> bool:
        await asyncio.to_thread(self._require().head_bucket, Bucket=self._bucket)
        return True

    def _require(self) -> Any:
        if self._client is None:
            raise StorageError("S3ObjectStore is not started (call startup() first)")
        return self._client

    def _full_key(self, key: str) -> str:
        key = normalize_key(key)
        return f"{self._prefix}/{key}" if self._prefix else key

    async def put(self, key: str, data: bytes, content_type: str | None = None) -> str:
        key = normalize_key(key)
        args: dict[str, Any] = {
            "Bucket": self._bucket,
            "Key": self._full_key(key),
            "Body": bytes(data),
        }
        if content_type:
            args["ContentType"] = content_type
        if self._sse:
            args["ServerSideEncryption"] = self._sse
            if self._kms_key_id and self._sse == "aws:kms":
                args["SSEKMSKeyId"] = self._kms_key_id
        await asyncio.to_thread(self._require().put_object, **args)
        return key

    async def get(self, key: str) -> bytes:
        client = self._require()
        full = self._full_key(key)

        def read() -> bytes:
            response = client.get_object(Bucket=self._bucket, Key=full)
            return response["Body"].read()

        try:
            return await asyncio.to_thread(read)
        except Exception as exc:
            if _error_code(exc) in _MISSING_CODES:
                raise ObjectNotFoundError(key) from exc
            raise

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(
            self._require().delete_object, Bucket=self._bucket, Key=self._full_key(key)
        )

    async def exists(self, key: str) -> bool:
        try:
            await asyncio.to_thread(
                self._require().head_object, Bucket=self._bucket, Key=self._full_key(key)
            )
        except Exception as exc:
            if _error_code(exc) in _MISSING_CODES:
                return False
            raise
        return True
