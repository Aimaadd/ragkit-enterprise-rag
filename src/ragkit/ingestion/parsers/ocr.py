"""OCR (Tesseract) for images and scanned PDFs. Dependencies are imported lazily."""

from __future__ import annotations

import io

from ragkit.core.errors import optional_import
from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed
from ragkit.ingestion.parsers.pdf import text_to_blocks


def ocr_image(image: object, *, lang: str = "fra+eng") -> str:
    pytesseract = optional_import("pytesseract", "ocr")
    return str(pytesseract.image_to_string(image, lang=lang))


def ocr_pdf_page(content: bytes, page_number: int, *, lang: str = "fra+eng", dpi: int = 200) -> str:
    """OCR one (1-based) PDF page. Needs pytesseract + pdf2image (+ poppler/tesseract binaries)."""
    pdf2image = optional_import("pdf2image", "ocr")
    images = pdf2image.convert_from_bytes(
        content, dpi=dpi, first_page=page_number, last_page=page_number
    )
    return "\n".join(ocr_image(img, lang=lang) for img in images)


@register("parser", "ocr")
class OcrParser(ThreadedParser):
    """Images (png/jpeg/tiff...) and scanned PDFs through Tesseract."""

    mime_types = (
        "image/png", "image/jpeg", "image/tiff", "image/bmp", "image/gif", "image/webp",
    )
    extensions = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp")

    def __init__(self, lang: str = "fra+eng", dpi: int = 200) -> None:
        self.lang = lang
        self.dpi = dpi

    def supports(self, mime_type: str, filename: str | None = None) -> bool:
        return super().supports(mime_type, filename) or mime_type == "application/pdf"

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        blocks: list[Block] = []
        if mime_type == "application/pdf" or content.startswith(b"%PDF"):
            pypdf = optional_import("pypdf", "parsing")
            n_pages = len(pypdf.PdfReader(io.BytesIO(content)).pages)
            for i in range(1, n_pages + 1):
                blocks.extend(
                    text_to_blocks(ocr_pdf_page(content, i, lang=self.lang, dpi=self.dpi), page=i)
                )
            return build_parsed(blocks, page_count=n_pages, metadata={"ocr": True})
        pil_image = optional_import("PIL.Image", "ocr")
        text = ocr_image(pil_image.open(io.BytesIO(content)), lang=self.lang)
        blocks = text_to_blocks(text, page=1)
        if not blocks:
            blocks = [Block(type=BlockType.PARAGRAPH, text=text.strip(), page=1)] if text.strip() else []
        return build_parsed(blocks, page_count=1, metadata={"ocr": True})
