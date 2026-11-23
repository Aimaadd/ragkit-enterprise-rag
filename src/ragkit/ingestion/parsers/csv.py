"""CSV / TSV parser: rows as markdown tables split by row groups (header repeated)."""

from __future__ import annotations

import csv as _csv
import io
import os

from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed, decode_text, table_blocks_from_rows


@register("parser", "csv")
class CsvParser(ThreadedParser):
    mime_types = ("text/csv", "application/csv", "text/tab-separated-values")
    extensions = (".csv", ".tsv")

    def __init__(self, rows_per_table: int = 40, max_rows: int = 20000) -> None:
        self.rows_per_table = rows_per_table
        self.max_rows = max_rows

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        text = decode_text(content)
        sample = text[:4096]
        try:
            dialect = _csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except _csv.Error:
            dialect = _csv.excel_tab if (filename or "").lower().endswith(".tsv") else _csv.excel
        from ragkit.ingestion.parsers.xlsx import clean_rows

        reader = _csv.reader(io.StringIO(text), dialect)
        rows = clean_rows(reader, self.max_rows)
        stem = os.path.splitext(os.path.basename(filename or ""))[0] or "Données"
        blocks: list[Block] = []
        if rows:
            blocks.append(Block(type=BlockType.HEADING, text=stem, level=1))
            blocks.extend(table_blocks_from_rows(rows, rows_per_table=self.rows_per_table))
        return build_parsed(blocks, title=stem, metadata={"rows": max(len(rows) - 1, 0)})
