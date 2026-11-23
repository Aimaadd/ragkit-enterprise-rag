"""DOCX parser (python-docx): heading styles, lists, tables."""

from __future__ import annotations

import io
import re
from typing import Any

from ragkit.core.errors import IngestionError, optional_import
from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed, detect_qa, make_table

_HEADING_STYLE = re.compile(r"^(?:heading|titre|überschrift|título)\s*(\d)$", re.I)
_TITLE_STYLES = {"title", "titre", "titre du document"}
_LIST_STYLE = re.compile(r"list|liste|puce|bullet|number|numér|enumer", re.I)
_ORDERED_STYLE = re.compile(r"number|numér|enumer", re.I)


def _is_ordered(doc: Any, paragraph: Any, style_name: str) -> bool:
    if _ORDERED_STYLE.search(style_name):
        return True
    try:
        num_pr = paragraph._p.pPr.numPr
        num_id = num_pr.numId.val
        ilvl = num_pr.ilvl.val if num_pr.ilvl is not None else 0
        numbering = doc.part.numbering_part.element
        abstract = numbering.xpath(f'w:num[@w:numId="{num_id}"]/w:abstractNumId/@w:val')[0]
        fmt = numbering.xpath(
            f'w:abstractNum[@w:abstractNumId="{abstract}"]/w:lvl[@w:ilvl="{ilvl}"]/w:numFmt/@w:val'
        )
        return bool(fmt) and fmt[0] != "bullet"
    except Exception:
        return False


def _list_info(doc: Any, paragraph: Any, style_name: str) -> tuple[int, bool] | None:
    try:
        ppr = paragraph._p.pPr
        num_pr = ppr.numPr if ppr is not None else None
    except Exception:
        num_pr = None
    if num_pr is None and not _LIST_STYLE.search(style_name):
        return None
    level = 0
    if num_pr is not None and num_pr.ilvl is not None:
        level = int(num_pr.ilvl.val)
    else:
        m = re.search(r"(\d)\s*$", style_name)
        level = max(int(m.group(1)) - 1, 0) if m else 0
    return level, _is_ordered(doc, paragraph, style_name)


def _render_list(items: list[tuple[int, bool, str]]) -> str:
    counters: dict[int, int] = {}
    lines: list[str] = []
    for level, ordered, text in items:
        for deeper in [k for k in counters if k > level]:
            del counters[deeper]
        counters[level] = counters.get(level, 0) + 1
        marker = f"{counters[level]}." if ordered else "-"
        lines.append("  " * level + f"{marker} {text}")
    return "\n".join(lines)


def _table_block(table: Any) -> Block | None:
    rows: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        prev = None
        for cell in row.cells:
            cells.append("" if prev is not None and cell._tc is prev else cell.text)
            prev = cell._tc
        if any(c.strip() for c in cells):
            rows.append(cells)
    if not rows:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    return Block(type=BlockType.TABLE, text=make_table(rows[0], rows[1:]))


@register("parser", "docx")
class DocxParser(ThreadedParser):
    mime_types = ("application/vnd.openxmlformats-officedocument.wordprocessingml.document",)
    extensions = (".docx", ".docm")

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        docx = optional_import("docx", "parsing")
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        try:
            doc = docx.Document(io.BytesIO(content))
        except Exception as exc:
            raise IngestionError(f"Cannot read DOCX: {exc}") from exc

        blocks: list[Block] = []
        list_items: list[tuple[int, bool, str]] = []
        title: str | None = None

        def flush_list() -> None:
            if list_items:
                blocks.append(Block(type=BlockType.LIST, text=_render_list(list_items)))
                list_items.clear()

        for child in doc.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "tbl":
                flush_list()
                if (tb := _table_block(Table(child, doc))) is not None:
                    blocks.append(tb)
            elif tag == "p":
                p = Paragraph(child, doc)
                text = p.text.strip()
                if not text:
                    continue
                style_name = (p.style.name if p.style is not None else "") or ""
                if m := _HEADING_STYLE.match(style_name.strip()):
                    flush_list()
                    blocks.append(
                        Block(type=BlockType.HEADING, text=text, level=min(max(int(m.group(1)), 1), 6))
                    )
                elif style_name.strip().lower() in _TITLE_STYLES:
                    flush_list()
                    title = title or text
                elif info := _list_info(doc, p, style_name):
                    if list_items and info[1] != list_items[-1][1] and info[0] <= list_items[-1][0]:
                        flush_list()  # numbered -> bullet (or back) starts a new list
                    list_items.append((info[0], info[1], text))
                else:
                    flush_list()
                    blocks.append(Block(type=BlockType.PARAGRAPH, text=text))
        flush_list()

        props = doc.core_properties
        title = title or (props.title or "").strip() or None
        meta = {k: v for k, v in {"author": props.author, "subject": props.subject}.items() if v}
        return build_parsed(detect_qa(blocks), title=title, metadata=meta)
