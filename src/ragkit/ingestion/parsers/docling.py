"""Docling parser (optional, high-fidelity PDF/Office layout analysis). Imported lazily."""

from __future__ import annotations

import io
from typing import Any

from ragkit.core.errors import IngestionError, optional_import
from ragkit.core.models import BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser, extension, normalize_mime
from ragkit.ingestion.parsers._markdown import build_parsed, parse_markdown

_MIMES = (
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/html",
    "image/png",
    "image/jpeg",
)
_EXTS = (".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".png", ".jpg", ".jpeg")


@register("parser", "docling")
class DoclingParser(ThreadedParser):
    """Docling converts to markdown; we re-parse it into blocks. Needs ``uv sync --extra docling``."""

    mime_types = _MIMES
    extensions = _EXTS

    def __init__(self) -> None:
        self._converter: Any = None

    def supports(self, mime_type: str, filename: str | None = None) -> bool:
        return normalize_mime(mime_type) in _MIMES or extension(filename) in _EXTS

    def _get_converter(self) -> Any:
        if self._converter is None:
            module = optional_import("docling.document_converter", "docling")
            self._converter = module.DocumentConverter()
        return self._converter

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        converter = self._get_converter()
        stream_mod = optional_import("docling.datamodel.base_models", "docling")
        try:
            source = stream_mod.DocumentStream(
                name=filename or "document", stream=io.BytesIO(content)
            )
            result = converter.convert(source)
            markdown = result.document.export_to_markdown()
        except Exception as exc:
            raise IngestionError(f"Docling failed: {exc}") from exc
        blocks = parse_markdown(markdown)
        title = next((b.text for b in blocks if b.type is BlockType.HEADING and b.level == 1), None)
        return build_parsed(blocks, title=title, metadata={"parser": "docling"})
