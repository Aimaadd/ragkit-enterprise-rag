"""Markdown / plain text parser (also the universal fallback)."""

from __future__ import annotations

import os

from ragkit.core.models import BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed, decode_text, parse_markdown


@register("parser", "markdown", "text")
class MarkdownParser(ThreadedParser):
    """Parses markdown structure: headings, (numbered) lists, tables, fenced code, FAQ pairs."""

    mime_types = ("text/markdown", "text/x-markdown", "text/plain")
    extensions = (".md", ".markdown", ".txt", ".text", ".rst", ".log")

    def __init__(self, detect_faq: bool = True) -> None:
        self.detect_faq = detect_faq

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        blocks = parse_markdown(decode_text(content), detect_faq=self.detect_faq)
        title = next((b.text for b in blocks if b.type is BlockType.HEADING and b.level == 1), None)
        parsed = build_parsed(blocks, title=title)
        if parsed.title is None and filename:
            parsed.title = os.path.splitext(os.path.basename(filename))[0] or None
        return parsed
