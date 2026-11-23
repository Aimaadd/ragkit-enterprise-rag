"""PPTX parser (python-pptx): one section per slide."""

from __future__ import annotations

import io
from typing import Any

from ragkit.core.errors import IngestionError, optional_import
from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed, make_table


@register("parser", "pptx")
class PptxParser(ThreadedParser):
    """Each slide becomes a level-1 heading (its title) followed by its content.

    ``include_notes``: append speaker notes as a paragraph of the slide.
    """

    mime_types = ("application/vnd.openxmlformats-officedocument.presentationml.presentation",)
    extensions = (".pptx", ".pptm")

    def __init__(self, include_notes: bool = True) -> None:
        self.include_notes = include_notes

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        pptx = optional_import("pptx", "parsing")
        try:
            prs = pptx.Presentation(io.BytesIO(content))
        except Exception as exc:
            raise IngestionError(f"Cannot read PPTX: {exc}") from exc

        blocks: list[Block] = []
        first_title: str | None = None
        for number, slide in enumerate(prs.slides, start=1):
            title_shape = slide.shapes.title
            title = (title_shape.text_frame.text.strip() if title_shape is not None else "") or ""
            first_title = first_title or title or None
            blocks.append(
                Block(
                    type=BlockType.HEADING,
                    text=title or f"Diapositive {number}",
                    level=1,
                    page=number,
                )
            )
            for shape in slide.shapes:
                if shape is title_shape:
                    continue
                blocks.extend(self._shape_blocks(shape, number, title_shape))
            if self.include_notes and slide.has_notes_slide:
                notes = (slide.notes_slide.notes_text_frame.text or "").strip()
                if notes:
                    blocks.append(
                        Block(type=BlockType.PARAGRAPH, text=f"Notes : {notes}", page=number)
                    )

        props = prs.core_properties
        title = (props.title or "").strip() or first_title
        return build_parsed(blocks, title=title, page_count=len(prs.slides))

    def _shape_blocks(self, shape: Any, page: int, title_shape: Any) -> list[Block]:
        out: list[Block] = []
        if getattr(shape, "shape_type", None) == 6:  # GROUP
            for sub in shape.shapes:
                out.extend(self._shape_blocks(sub, page, title_shape))
            return out
        if getattr(shape, "has_table", False) and shape.has_table:
            rows = [[c.text for c in r.cells] for r in shape.table.rows]
            rows = [r for r in rows if any(c.strip() for c in r)]
            if rows:
                out.append(Block(type=BlockType.TABLE, text=make_table(rows[0], rows[1:]), page=page))
            return out
        if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
            paras = [(p.level, "".join(r.text for r in p.runs).strip() or p.text.strip())
                     for p in shape.text_frame.paragraphs]
            paras = [(lvl, t) for lvl, t in paras if t]
            if not paras:
                return out
            is_list = len(paras) > 1 and (
                getattr(shape, "is_placeholder", False) or any(lvl > 0 for lvl, _ in paras)
            )
            if is_list:
                text = "\n".join("  " * lvl + f"- {t}" for lvl, t in paras)
                out.append(Block(type=BlockType.LIST, text=text, page=page))
            else:
                out.extend(Block(type=BlockType.PARAGRAPH, text=t, page=page) for _, t in paras)
            return out
        descr = None
        try:
            descr = shape._element.xpath(".//p:cNvPr/@descr")
        except Exception:
            descr = None
        if descr and descr[0].strip():
            out.append(Block(type=BlockType.IMAGE, text=descr[0].strip(), page=page))
        return out
