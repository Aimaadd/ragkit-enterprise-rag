"""S3 / MinIO connector (boto3, extra ``s3``)."""

from __future__ import annotations

import asyncio
import posixpath
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ragkit.connectors._common import (
    DEFAULT_MIME,
    GlobFilter,
    LocalConnector,
    decode_ts,
    derive_title,
    encode_ts,
    guess_mime,
    parse_options,
    split_principals,
)
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError, optional_import
from ragkit.core.models import ConnectorEvent, SourceDocument, utcnow
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

# S3 LastModified has 1s resolution and clocks may differ: re-check a small window.
CURSOR_SAFETY_MARGIN = timedelta(seconds=2)


class S3Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bucket: str
    prefix: str = ""
    endpoint_url: str | None = None  # MinIO & co
    region: str | None = None
    access_key: str | None = None  # default boto3 credential chain when omitted
    secret_key: str | None = None
    include: list[str] = Field(default_factory=lambda: ["**/*"])
    exclude: list[str] = Field(default_factory=list)
    acl_metadata_key: str | None = None  # user-metadata key with comma-separated principals
    max_file_mb: float = 50


@register("connector", "s3")
class S3Connector(LocalConnector):
    """Lists the bucket on every sync; objects with LastModified <= cursor yield SEEN."""

    source_system = "s3"
    emits_deletes = False

    def __init__(self, config: ConnectorConfig):
        super().__init__(config)
        self.options = parse_options(S3Options, config)
        if bool(self.options.access_key) != bool(self.options.secret_key):
            raise ConnectorError(
                f"connector '{config.name}': access_key and secret_key must be set together"
            )
        self._filter = GlobFilter(self.options.include, self.options.exclude)
        self._client_obj: Any = None

    def _make_client(self) -> Any:
        boto3 = optional_import("boto3", "s3")
        botocore_config = optional_import("botocore.config", "s3")
        opts = self.options
        kwargs: dict[str, Any] = {}
        if opts.endpoint_url:
            kwargs["endpoint_url"] = opts.endpoint_url
        if opts.region:
            kwargs["region_name"] = opts.region
        if opts.access_key and opts.secret_key:
            kwargs["aws_access_key_id"] = opts.access_key
            kwargs["aws_secret_access_key"] = opts.secret_key
        cfg: dict[str, Any] = {"retries": {"max_attempts": 5, "mode": "standard"}}
        if opts.endpoint_url:
            cfg["s3"] = {"addressing_style": "path"}
        return boto3.client("s3", config=botocore_config.Config(**cfg), **kwargs)

    @property
    def client(self) -> Any:
        if self._client_obj is None:
            self._client_obj = self._make_client()
        return self._client_obj

    # ------------------------------------------------------------------ blocking helpers

    def _list(self) -> list[dict[str, Any]]:
        objects: list[dict[str, Any]] = []
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.options.bucket, Prefix=self.options.prefix):
                objects.extend(page.get("Contents", []))
        except Exception as exc:
            raise ConnectorError(f"cannot list s3://{self.options.bucket}: {exc}") from exc
        return objects

    def _rel(self, key: str) -> str:
        prefix = self.options.prefix
        return key[len(prefix):].lstrip("/") if prefix and key.startswith(prefix) else key

    def _fetch(self, obj: dict[str, Any]) -> SourceDocument:
        key: str = obj["Key"]
        resp = self.client.get_object(Bucket=self.options.bucket, Key=key)
        body = resp["Body"]
        try:
            content: bytes = body.read()
        finally:
            close = getattr(body, "close", None)
            if close:
                close()
        user_meta = {str(k).lower(): v for k, v in (resp.get("Metadata") or {}).items()}
        acl: list[str] = []
        if self.options.acl_metadata_key:
            acl = split_principals(user_meta.get(self.options.acl_metadata_key.lower()))
        filename = posixpath.basename(key)
        mime = guess_mime(filename, default="")
        if not mime:
            header = (resp.get("ContentType") or "").split(";")[0].strip().lower()
            mime = header if header and header != "binary/octet-stream" else DEFAULT_MIME
        etag = str(obj.get("ETag", "")).strip('"') or None
        modified = obj.get("LastModified")
        return SourceDocument(
            source_system=self.source_system,
            source_id=key,
            title=derive_title(filename, content, mime),
            content=content,
            mime_type=mime,
            filename=filename,
            url=f"s3://{self.options.bucket}/{key}",
            version=etag,
            acl=acl,
            source_updated_at=modified,
            metadata=self._merge_metadata({"bucket": self.options.bucket, "key": key}),
        )

    # ------------------------------------------------------------------ connector API

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        start = utcnow()
        since = decode_ts(cursor)
        max_bytes = int(self.options.max_file_mb * 1024 * 1024)
        objects = await asyncio.to_thread(self._list)
        failed: list[datetime] = []
        for obj in objects:
            key = obj["Key"]
            if key.endswith("/") or not self._filter.matches(self._rel(key)):
                continue
            modified: datetime | None = obj.get("LastModified")
            if modified is not None and modified.tzinfo is None:
                modified = modified.replace(tzinfo=UTC)
            if since is not None and modified is not None and modified <= since:
                yield self._seen(key)
                continue
            if obj.get("Size", 0) > max_bytes:
                log.warning("Skipping s3://%s/%s: larger than max_file_mb", self.options.bucket, key)
                continue
            try:
                document = await asyncio.to_thread(self._fetch, obj)
            except Exception as exc:
                log.error("Cannot fetch s3://%s/%s: %s", self.options.bucket, key, exc)
                if modified is not None:
                    failed.append(modified)
                yield self._seen(key)
                continue
            yield self._upsert(document)
        cursor_time = start - CURSOR_SAFETY_MARGIN
        if failed:
            cursor_time = min(cursor_time, min(failed) - timedelta(milliseconds=1))
        self._next_cursor = encode_ts(cursor_time)

    async def healthcheck(self) -> bool:
        try:
            await asyncio.to_thread(self.client.head_bucket, Bucket=self.options.bucket)
        except Exception:
            return False
        return True

    async def aclose(self) -> None:
        self._client_obj = None
