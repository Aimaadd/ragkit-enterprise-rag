"""Object key validation shared by every object store."""

from __future__ import annotations

from ragkit.storage.errors import InvalidKeyError


def normalize_key(key: str) -> str:
    """Return a clean posix relative key or raise :class:`InvalidKeyError`.

    Keys are ``/``-separated relative paths: no empty, ``.`` or ``..`` segments, no backslash,
    no leading slash, no control characters.
    """
    if not isinstance(key, str) or not key:
        raise InvalidKeyError("Object key must be a non-empty string")
    if "\\" in key or any(ord(ch) < 32 for ch in key):
        raise InvalidKeyError(f"Invalid character in object key {key!r}")
    if key.startswith("/"):
        raise InvalidKeyError(f"Object key must be relative: {key!r}")
    parts = key.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise InvalidKeyError(f"Invalid segment in object key {key!r}")
    return key
