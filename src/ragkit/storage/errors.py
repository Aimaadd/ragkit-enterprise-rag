"""Errors raised by the storage layer (identical across backends)."""

from __future__ import annotations

from ragkit.core.errors import RagkitError


class StorageError(RagkitError):
    """Base class for storage errors."""


class NotFoundError(StorageError):
    """A referenced row/object does not exist (document, conversation, message...)."""


class ObjectNotFoundError(NotFoundError):
    """An object key does not exist in the object store."""


class ConflictError(StorageError):
    """A uniqueness constraint was violated (e.g. same source/version under another id)."""


class InvalidKeyError(StorageError, ValueError):
    """An object key is empty, absolute or tries to escape the store root."""
