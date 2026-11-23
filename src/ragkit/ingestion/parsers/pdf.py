"""PDF parser (pypdf) with heading heuristics and optional OCR for scanned pages."""

from __future__ import annotations

import io
import re

from ragkit.core.errors import IngestionError, MissingDependencyError, optional_import
from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed, detect_qa

log = get_logger(__name__)

_BULLET_RE = re.compile(r"^\s*([-•▪●◦*–])\s+(.*)$")
_PAGE_LINE_RE = re.compile(r"^(?:page|p\.?)?\s*\d{1,4}(?:\s*(?:/|sur|of)\s*\d{1,4})?$", re.I)
_NUM_ITEM_RE = re.compile(r"^\s*(\d{1,3})[.)]\s+(.*)$")
_NUM_HEADING_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,4})\.?\s+([A-ZÀ-ÖØ-Ý].{1,100})$")
_SIMPLE_NUM_HEADING_RE = re.compile(r"^(\d{1,2})[.)]?\s+([A-ZÀ-ÖØ-Ý][^.!?;:,]{2,70})$")
_KEYWORD_HEADING_RE = re.compile(
    r"^(Chapitre|Partie|Titre|Annexe|Section|Article|Chapter|Part|Appendix)\s+[\dIVXLCA-Z]{1,5}\b.{0,80}$",
    re.I,
)
_KEYWORD_LEVEL = {"chapitre": 1, "partie": 1, "titre": 1, "annexe": 1, "chapter": 1, "part": 1,
                  "appendix": 1, "section": 2, "article": 2}


def _is_all_caps_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return (
        len(letters) >= 3
        and line == line.upper()
        and len(line) <= 80
        and len(line.split()) <= 10
        and not line.endswith((".", ",", ";"))
    )


def heading_level(line: str, *, prev_num: int | None = None, next_line: str = "") -> int | None:
    """Heading level for a line, or None. ``prev_num``: number of the previous list item."""
    s = line.strip()
    if not s or len(s) > 110:
        return None
    if m := _NUM_HEADING_RE.match(s):
        if len(s.split()) <= 14 and not s.endswith((",", ";")):
            return min(m.group(1).count(".") + 1, 6)
        return None
    if m := _KEYWORD_HEADING_RE.match(s):
        return _KEYWORD_LEVEL.get(m.group(1).lower(), 1)
    if m := _SIMPLE_NUM_HEADING_RE.match(s):
        n = int(m.group(1))
        nxt = _NUM_ITEM_RE.match(next_line.strip()) if next_line else None
        in_list = (prev_num is not None and prev_num == n - 1) or (nxt and int(nxt.group(1)) == n + 1)
        if len(s.split()) <= 7 and not in_list:
            return 1
        return None
    if _is_all_caps_heading(s) and not re.fullmatch(r"[\W\d_]+", s):
        return 1
    return None


def text_to_blocks(text: str, *, page: int | None = None) -> list[Block]:
    """Raw page text -> blocks, using layout-free heuristics (blank lines, bullets, headings)."""
    lines = [ln.rstrip() for ln in text.replace("\r", "\n").split("\n")]
    blocks: list[Block] = []
    para: list[str] = []
    items: list[str] = []
    ordered = False
    prev_num: int | None = None

    def flush_para() -> None:
        if para:
            blocks.append(Block(type=BlockType.PARAGRAPH, text="\n".join(para), page=page))
            para.clear()

    def flush_list() -> None:
        if items:
            blocks.append(Block(type=BlockType.LIST, text="\n".join(items), page=page))
            items.clear()

    for idx, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            flush_para()
            if items and not _next_is_item(lines, idx):
                flush_list()
            continue
        if m := _BULLET_RE.match(line):
            flush_para()
            if items and ordered:
                flush_list()
            ordered = False
            items.append(f"- {m.group(2)}")
            continue
        if m := _NUM_ITEM_RE.match(line):
            n = int(m.group(1))
            nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
            if heading_level(line, prev_num=prev_num, next_line=nxt) is None:
                flush_para()
                if items and not ordered:
                    flush_list()
                ordered = True
                prev_num = n
                items.append(f"{n}. {m.group(2)}")
                continue
        nxt = next((x for x in lines[idx + 1 :] if x.strip()), "")
        level = heading_level(line, prev_num=prev_num if items else None, next_line=nxt)
        if level is not None:
            flush_para()
            flush_list()
            prev_num = None
            blocks.append(Block(type=BlockType.HEADING, text=line, level=level, page=page))
            continue
        if items:  # continuation of the last list item vs new paragraph
            wrapped = line[:1].islower() or (
                not items[-1].rstrip().endswith((".", ";", ":", "!", "?"))
                and not _PAGE_LINE_RE.match(line)
                and not line.isupper()
            )
            if wrapped:
                items[-1] += " " + line
                continue
            flush_list()
        para.append(line)
    flush_para()
    flush_list()
    return blocks


def _next_is_item(lines: list[str], idx: int) -> bool:
    nxt = next((x for x in lines[idx + 1 :] if x.strip()), "")
    return bool(_BULLET_RE.match(nxt) or _NUM_ITEM_RE.match(nxt))


@register("parser", "pdf")
class PdfParser(ThreadedParser):
    """Text PDFs via pypdf. Pages with almost no text go through OCR when ``ocr='tesseract'``."""

    mime_types = ("application/pdf", "application/x-pdf")
    extensions = (".pdf",)

    def __init__(self, ocr: str = "none", min_page_chars: int = 25, ocr_lang: str = "fra+eng",
                 ocr_dpi: int = 200) -> None:
        if ocr not in ("none", "tesseract"):
            raise ValueError(f"Unknown ocr mode '{ocr}' (none|tesseract)")
        self.ocr = ocr
        self.min_page_chars = min_page_chars
        self.ocr_lang = ocr_lang
        self.ocr_dpi = ocr_dpi

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        pypdf = optional_import("pypdf", "parsing")
        try:
            reader = pypdf.PdfReader(io.BytesIO(content))
            if reader.is_encrypted and not reader.decrypt(""):
                raise IngestionError("Encrypted PDF (password required)")
            pages = reader.pages
            n_pages = len(pages)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(f"Cannot read PDF: {exc}") from exc

        blocks: list[Block] = []
        ocr_pages: list[int] = []
        for i in range(n_pages):
            try:
                text = pages[i].extract_text() or ""
            except Exception as exc:
                log.warning("pdf page %d extraction failed: %s", i + 1, exc)
                text = ""
            if len(text.strip()) < self.min_page_chars and self.ocr != "none":
                try:
                    from ragkit.ingestion.parsers.ocr import ocr_pdf_page

                    text = ocr_pdf_page(content, i + 1, lang=self.ocr_lang, dpi=self.ocr_dpi)
                    ocr_pages.append(i + 1)
                except MissingDependencyError:
                    raise
                except Exception as exc:
                    log.warning("OCR failed for page %d: %s", i + 1, exc)
            blocks.extend(text_to_blocks(text, page=i + 1))

        meta_title: str | None = None
        try:
            if reader.metadata and reader.metadata.title:
                meta_title = str(reader.metadata.title).strip() or None
        except Exception:
            meta_title = None
        metadata = {"ocr_pages": ocr_pages} if ocr_pages else {}
        return build_parsed(
            detect_qa(blocks), title=meta_title, page_count=n_pages, metadata=metadata
        )
