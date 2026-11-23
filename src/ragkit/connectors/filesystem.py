"""Local directory connector with ``_acl.yaml`` / ``<file>.meta.yaml`` sidecars.

See docs/connectors/filesystem.md for the sidecar format.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ragkit.connectors._common import (
    GlobFilter,
    LocalConnector,
    decode_ts,
    derive_title,
    encode_ts,
    guess_mime,
    parse_date,
    parse_options,
    sha_prefix,
    split_principals,
)
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, DocumentStatus, SourceDocument, utcnow
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

ACL_FILE = "_acl.yaml"
META_SUFFIX = ".meta.yaml"
DEFAULT_EXCLUDE = ["**/.*", "**/.*/**"]  # hidden files and directories
_META_KEYS = {
    "title", "version", "status", "valid_from", "valid_to", "owner", "language", "acl", "metadata",
}


class FilesystemOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    include: list[str] = Field(default_factory=lambda: ["**/*"])
    exclude: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDE))
    follow_symlinks: bool = False
    max_file_mb: float = 50


@dataclass
class _Entry:
    rel: str
    path: Path
    file_mtime: float
    mtime: float  # max(file, sidecar, governing _acl.yaml)
    meta: dict[str, Any] = field(default_factory=dict)
    acl: list[str] | None = None


def _load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@register("connector", "filesystem")
class FilesystemConnector(LocalConnector):
    """Walks a directory; unchanged files (mtime <= cursor) yield SEEN, others UPSERT."""

    source_system = "filesystem"
    emits_deletes = False

    def __init__(self, config: ConnectorConfig):
        super().__init__(config)
        self.options = parse_options(FilesystemOptions, config)
        self.root = Path(self.options.path).expanduser().resolve()
        self._filter = GlobFilter(self.options.include, self.options.exclude)

    # ------------------------------------------------------------------ scanning

    def _acl_for_dir(
        self, rel_dir: str, cache: dict[str, tuple[list[str] | None, float] | Exception]
    ) -> tuple[list[str] | None, float]:
        """Nearest ``_acl.yaml`` (principals, mtime). Raises on an invalid file (fail closed)."""
        if rel_dir in cache:
            cached = cache[rel_dir]
            if isinstance(cached, Exception):
                raise cached
            return cached
        directory = self.root / rel_dir if rel_dir else self.root
        acl_file = directory / ACL_FILE
        if acl_file.is_file():
            try:
                data = _load_yaml(acl_file)
                if not isinstance(data, dict) or "principals" not in data:
                    raise ValueError("expected a mapping with a 'principals' list")
                result: tuple[list[str] | None, float] = (
                    split_principals(data["principals"]),
                    acl_file.stat().st_mtime,
                )
            except Exception as exc:
                error = ConnectorError(f"invalid {acl_file}: {exc}")
                cache[rel_dir] = error
                raise error from exc
        elif rel_dir:
            parent = rel_dir.rpartition("/")[0]
            result = self._acl_for_dir(parent, cache)
        else:
            result = (None, 0.0)
        cache[rel_dir] = result
        return result

    def _read_sidecar(self, path: Path) -> tuple[dict[str, Any], float]:
        sidecar = path.with_name(path.name + META_SUFFIX)
        if not sidecar.is_file():
            return {}, 0.0
        data = _load_yaml(sidecar) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{sidecar.name}: expected a mapping")
        unknown = set(data) - _META_KEYS
        if unknown:
            log.warning("%s: ignoring unknown keys %s", sidecar, sorted(unknown))
        return {k: v for k, v in data.items() if k in _META_KEYS}, sidecar.stat().st_mtime

    def _scan(self) -> list[_Entry]:
        if not self.root.is_dir():
            raise ConnectorError(f"filesystem path is not a directory: {self.root}")
        max_bytes = int(self.options.max_file_mb * 1024 * 1024)
        follow = self.options.follow_symlinks
        entries: list[_Entry] = []
        acl_cache: dict[str, tuple[list[str] | None, float] | Exception] = {}
        visited: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=follow):
            real = os.path.realpath(dirpath)
            if real in visited:
                dirnames[:] = []
                continue
            visited.add(real)
            rel_dir = Path(dirpath).relative_to(self.root).as_posix()
            rel_dir = "" if rel_dir == "." else rel_dir
            dirnames[:] = sorted(
                d for d in dirnames
                if not self._filter.prune_dir(f"{rel_dir}/{d}" if rel_dir else d)
            )
            for name in sorted(filenames):
                if name == ACL_FILE or name.endswith(META_SUFFIX):
                    continue
                path = Path(dirpath) / name
                rel = f"{rel_dir}/{name}" if rel_dir else name
                if not self._filter.matches(rel):
                    continue
                try:
                    if path.is_symlink() and not follow:
                        continue
                    st = path.stat()
                    if not path.is_file():
                        continue
                    if st.st_size > max_bytes:
                        log.warning("Skipping %s: larger than max_file_mb=%s", rel, self.options.max_file_mb)
                        continue
                    meta, meta_mtime = self._read_sidecar(path)
                    acl_dir, acl_mtime = self._acl_for_dir(rel_dir, acl_cache)
                    acl = split_principals(meta["acl"]) if "acl" in meta else acl_dir
                    entries.append(
                        _Entry(
                            rel=rel,
                            path=path,
                            file_mtime=st.st_mtime,
                            mtime=max(st.st_mtime, meta_mtime, acl_mtime),
                            meta=meta,
                            acl=acl,
                        )
                    )
                except Exception as exc:
                    log.error("Skipping %s: %s", rel, exc)
        return entries

    # ------------------------------------------------------------------ documents

    def _build(self, entry: _Entry) -> SourceDocument:
        content = entry.path.read_bytes()
        meta = entry.meta
        mime = guess_mime(entry.path.name)
        status = DocumentStatus(str(meta["status"]).lower()) if meta.get("status") else None
        extra = meta.get("metadata") or {}
        if not isinstance(extra, dict):
            raise ValueError("'metadata' must be a mapping")
        return SourceDocument(
            source_system=self.source_system,
            source_id=entry.rel,
            title=str(meta.get("title") or derive_title(entry.rel, content, mime)),
            content=content,
            mime_type=mime,
            filename=entry.path.name,
            url=entry.path.resolve().as_uri(),
            version=str(meta["version"]) if meta.get("version") is not None else sha_prefix(content),
            **({"status": status} if status else {}),
            valid_from=parse_date(meta.get("valid_from")),
            valid_to=parse_date(meta.get("valid_to")),
            owner=meta.get("owner"),
            language=meta.get("language"),
            acl=entry.acl or [],
            source_updated_at=datetime.fromtimestamp(entry.file_mtime, UTC),
            metadata=self._merge_metadata({"path": entry.rel}, extra),
        )

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        start = utcnow()
        since = decode_ts(cursor)
        entries = await asyncio.to_thread(self._scan)
        failed: list[float] = []
        for entry in entries:
            if since is not None and entry.mtime <= since.timestamp():
                yield self._seen(entry.rel)
                continue
            try:
                document = await asyncio.to_thread(self._build, entry)
            except Exception as exc:
                log.error("Cannot read %s: %s", entry.rel, exc)
                failed.append(entry.mtime)
                yield self._seen(entry.rel)  # do not let a transient error delete the document
                continue
            yield self._upsert(document)
        # retry failed files on the next sync
        floor = min(failed, default=None)
        cursor_time = start
        if floor is not None:
            cursor_time = min(start, datetime.fromtimestamp(floor, UTC) - timedelta(milliseconds=1))
        self._next_cursor = encode_ts(cursor_time)

    async def healthcheck(self) -> bool:
        return self.root.is_dir()
