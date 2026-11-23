"""XLSX parser (openpyxl): each sheet is a section, rows are markdown tables."""

from __future__ import annotations

import io
from datetime import date, datetime
from typing import Any

from ragkit.core.errors import IngestionError, optional_import
from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed, table_blocks_from_rows


def format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "oui" if value else "non"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat(" ")
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def clean_rows(rows: Any, max_rows: int) -> list[list[str]]:
    """Drop empty rows and trailing empty columns; stop after ``max_rows`` rows."""
    out: list[list[str]] = []
    for raw in rows:
        cells = [format_cell(c) for c in raw]
        if any(c.strip() for c in cells):
            out.append(cells)
        if len(out) >= max_rows:
            break
    if not out:
        return []
    width = max(max((i for i, c in enumerate(r) if c.strip()), default=-1) for r in out) + 1
    return [r[:width] + [""] * (width - len(r[:width])) for r in out]


@register("parser", "xlsx")
class XlsxParser(ThreadedParser):
    """Large sheets are split by groups of ``rows_per_table`` rows, header repeated."""

    mime_types = ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",)
    extensions = (".xlsx", ".xlsm")

    def __init__(self, rows_per_table: int = 40, max_rows: int = 20000) -> None:
        self.rows_per_table = rows_per_table
        self.max_rows = max_rows

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        openpyxl = optional_import("openpyxl", "parsing")
        try:
            wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        except Exception as exc:
            raise IngestionError(f"Cannot read XLSX: {exc}") from exc
        blocks: list[Block] = []
        try:
            for ws in wb.worksheets:
                if getattr(ws, "sheet_state", "visible") != "visible":
                    continue
                rows = clean_rows(ws.iter_rows(values_only=True), self.max_rows)
                if not rows:
                    continue
                blocks.append(Block(type=BlockType.HEADING, text=ws.title, level=1))
                blocks.extend(table_blocks_from_rows(rows, rows_per_table=self.rows_per_table))
            title = (wb.properties.title or "").strip() or None
        finally:
            wb.close()
        return build_parsed(blocks, title=title, metadata={"sheets": [b.text for b in blocks if b.type is BlockType.HEADING]})
