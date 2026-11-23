"""Local filesystem object store."""

from __future__ import annotations

import asyncio
import contextlib
import os
import uuid
from pathlib import Path

from ragkit.core.interfaces import ObjectStore
from ragkit.core.registry import register
from ragkit.storage.errors import InvalidKeyError, ObjectNotFoundError
from ragkit.storage.objects._keys import normalize_key


@register("object_store", "local")
class LocalObjectStore(ObjectStore):
    """Stores objects as files under ``path``; keys are posix relative paths.

    Writes are atomic (temp file in the target directory + ``os.replace``). Keys cannot escape
    the root (``..``, absolute paths and symlinks pointing outside are rejected).
    """

    def __init__(self, path: str | os.PathLike[str] = "./data/objects"):
        self._root = Path(path).expanduser().resolve()

    @property
    def root(self) -> Path:
        return self._root

    async def startup(self) -> None:
        await asyncio.to_thread(self._root.mkdir, parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        key = normalize_key(key)
        path = (self._root / key).resolve()
        if not path.is_relative_to(self._root) or path == self._root:
            raise InvalidKeyError(f"Object key escapes the store root: {key!r}")
        return path

    async def put(self, key: str, data: bytes, content_type: str | None = None) -> str:
        path = self._path(key)
        await asyncio.to_thread(self._write, path, bytes(data))
        return normalize_key(key)

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()

    async def get(self, key: str) -> bytes:
        path = self._path(key)
        try:
            return await asyncio.to_thread(path.read_bytes)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise ObjectNotFoundError(key) from None

    async def delete(self, key: str) -> None:
        path = self._path(key)
        with contextlib.suppress(FileNotFoundError, IsADirectoryError, NotADirectoryError):
            await asyncio.to_thread(path.unlink)

    async def exists(self, key: str) -> bool:
        path = self._path(key)
        return await asyncio.to_thread(path.is_file)

    async def healthcheck(self) -> bool:
        return await asyncio.to_thread(os.access, self._root, os.W_OK)
