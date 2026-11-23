"""Default parser: dispatches by mime type / extension / magic bytes to the format parsers."""

from __future__ import annotations

import io
import zipfile
from typing import Any

from ragkit.core.errors import IngestionError, MissingDependencyError
from ragkit.core.interfaces import Parser
from ragkit.core.models import ParsedDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register, resolve
from ragkit.ingestion.parsers._base import extension, normalize_mime

log = get_logger(__name__)

_MIME_KINDS = {
    "text/plain": "markdown",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/html": "html",
    "application/xhtml+xml": "html",
    "application/pdf": "pdf",
    "application/x-pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "text/csv": "csv",
    "application/csv": "csv",
    "text/tab-separated-values": "csv",
    "message/rfc822": "email",
}
_EXT_KINDS = {
    ".md": "markdown", ".markdown": "markdown", ".txt": "markdown", ".text": "markdown",
    ".rst": "markdown", ".log": "markdown", ".html": "html", ".htm": "html", ".xhtml": "html",
    ".pdf": "pdf", ".docx": "docx", ".docm": "docx", ".pptx": "pptx", ".pptm": "pptx",
    ".xlsx": "xlsx", ".xlsm": "xlsx", ".csv": "csv", ".tsv": "csv", ".eml": "email",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".tif": "image", ".tiff": "image",
    ".bmp": "image", ".gif": "image", ".webp": "image",
}
_DOCLING_KINDS = {"pdf", "docx", "pptx", "xlsx", "html"}


def sniff_kind(content: bytes) -> str | None:
    head = content[:2048].lstrip().lower()
    if content.startswith(b"%PDF"):
        return "pdf"
    if content.startswith(b"PK\x03\x04"):
        try:
            names = zipfile.ZipFile(io.BytesIO(content)).namelist()
        except zipfile.BadZipFile:
            return None
        for prefix, kind in (("word/", "docx"), ("ppt/", "pptx"), ("xl/", "xlsx")):
            if any(n.startswith(prefix) for n in names):
                return kind
        return None
    if head.startswith((b"<!doctype html", b"<html")):
        return "html"
    if head.startswith((b"received:", b"return-path:", b"delivered-to:", b"mime-version:")):
        return "email"
    if content.startswith((b"\x89PNG", b"\xff\xd8\xff", b"II*\x00", b"MM\x00*", b"GIF8")):
        return "image"
    return None


def detect_kind(content: bytes, mime_type: str | None, filename: str | None) -> str | None:
    """Parser kind for a file: 'pdf' | 'docx' | ... | 'image' | None (unknown)."""
    by_mime = _MIME_KINDS.get(normalize_mime(mime_type))
    if by_mime is None and normalize_mime(mime_type).startswith("image/"):
        by_mime = "image"
    by_ext = _EXT_KINDS.get(extension(filename))
    if by_mime and by_mime != "markdown":
        return by_mime
    return by_ext or by_mime or sniff_kind(content)


@register("parser", "auto")
class AutoParser(Parser):
    """``parser: {type: auto, options: {prefer_docling: false, ocr: none|tesseract}}``.

    Unknown text types fall back to UTF-8 text; unknown binaries raise ``IngestionError``.
    """

    def __init__(self, prefer_docling: bool = False, ocr: str = "none", **options: Any) -> None:
        if ocr not in ("none", "tesseract"):
            raise ValueError(f"Unknown ocr mode '{ocr}' (none|tesseract)")
        self.prefer_docling = prefer_docling
        self.ocr = ocr
        self.options = options
        self._parsers: dict[str, Parser] = {}

    def supports(self, mime_type: str, filename: str | None = None) -> bool:
        return True

    def _get(self, kind: str) -> Parser:
        if kind not in self._parsers:
            name = "ocr" if kind == "image" else kind
            kwargs: dict[str, Any] = {}
            if kind == "pdf":
                kwargs["ocr"] = self.ocr
            if kind in ("xlsx", "csv") and "rows_per_table" in self.options:
                kwargs["rows_per_table"] = self.options["rows_per_table"]
            self._parsers[kind] = resolve("parser", name)(**kwargs)
        return self._parsers[kind]

    async def parse(
        self, content: bytes, mime_type: str, filename: str | None = None
    ) -> ParsedDocument:
        kind = detect_kind(content, mime_type, filename)
        if kind == "image" and self.ocr == "none":
            raise IngestionError("Image documents need OCR: set parser.options.ocr: tesseract")
        if kind is None:
            if b"\x00" in content[:4096]:
                raise IngestionError(f"Unsupported binary content ({mime_type})")
            kind = "markdown"
        if self.prefer_docling and kind in _DOCLING_KINDS:
            try:
                parsed = await self._get("docling").parse(content, mime_type, filename)
                parsed.metadata.setdefault("parser", "docling")
                return parsed
            except (MissingDependencyError, IngestionError) as exc:
                log.warning("docling unavailable/failed (%s); using native %s parser", exc, kind)
        parsed = await self._get(kind).parse(content, mime_type, filename)
        parsed.metadata.setdefault("parser", kind)
        return parsed
