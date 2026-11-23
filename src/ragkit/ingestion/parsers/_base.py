"""Base class for the format-specific parsers."""

from __future__ import annotations

import asyncio
import os
from abc import abstractmethod
from typing import ClassVar

from ragkit.core.interfaces import Parser
from ragkit.core.models import ParsedDocument


def normalize_mime(mime_type: str | None) -> str:
    return (mime_type or "").split(";")[0].strip().lower()


def extension(filename: str | None) -> str:
    return os.path.splitext(filename or "")[1].lower()


class ThreadedParser(Parser):
    """Matches by mime type / extension; blocking parsing runs in a worker thread."""

    mime_types: ClassVar[tuple[str, ...]] = ()
    extensions: ClassVar[tuple[str, ...]] = ()

    def supports(self, mime_type: str, filename: str | None = None) -> bool:
        return normalize_mime(mime_type) in self.mime_types or extension(filename) in self.extensions

    async def parse(
        self, content: bytes, mime_type: str, filename: str | None = None
    ) -> ParsedDocument:
        return await asyncio.to_thread(self.parse_sync, content, mime_type, filename)

    @abstractmethod
    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument: ...
