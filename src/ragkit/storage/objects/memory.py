"""In-memory object store (tests)."""

from __future__ import annotations

from ragkit.core.interfaces import ObjectStore
from ragkit.core.registry import register
from ragkit.storage.errors import ObjectNotFoundError
from ragkit.storage.objects._keys import normalize_key


@register("object_store", "memory")
class MemoryObjectStore(ObjectStore):
    """Dict-backed object store; content is lost with the process."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[bytes, str | None]] = {}

    async def put(self, key: str, data: bytes, content_type: str | None = None) -> str:
        key = normalize_key(key)
        self._data[key] = (bytes(data), content_type)
        return key

    async def get(self, key: str) -> bytes:
        try:
            return self._data[normalize_key(key)][0]
        except KeyError:
            raise ObjectNotFoundError(key) from None

    async def delete(self, key: str) -> None:
        self._data.pop(normalize_key(key), None)

    async def exists(self, key: str) -> bool:
        return normalize_key(key) in self._data
