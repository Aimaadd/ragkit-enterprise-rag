"""Document cleaning: running headers/footers, page numbers, notices, Unicode, hyphenation, language."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.ingestion.parsers._markdown import assign_heading_paths, build_parsed, parse_markdown

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HSPACE_RE = re.compile(r"[ \t\u00a0\u2007\u202f]+")
_HYPHEN_RE = re.compile(r"(?<=[a-zà-ÿœ])-[ \t]*\n\s*(?=[a-zà-ÿœ])")
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:(?:page|p\.?)\s*)?\d{1,4}(?:\s*(?:/|sur|of)\s*\d{1,4})?(?:\s*[-–—])?\s*$",
    re.I,
)
_NOTICE_RE = re.compile(
    r"confidentiel|confidential|ne pas diffuser|diffusion restreinte|usage interne|internal use|"
    r"do not distribute|tous droits réservés|all rights reserved|©|copyright",
    re.I,
)
_NON_TEXT_BLOCKS = (BlockType.TABLE, BlockType.CODE, BlockType.QA, BlockType.IMAGE)

_FR_WORDS = frozenset(
    "le la les des du de et est un une que pour dans en au aux sur par avec ce cette qui pas "
    "sont ou nous vous il elle être à ses leur plus comme mais ont été sont peut doit".split()
)
_EN_WORDS = frozenset(
    "the and of to is in that for it with as on are this be by or from an at not you we have "
    "will can was were has which their your".split()
)
_WORD_RE = re.compile(r"[a-zà-ÿœ']+", re.I)


@dataclass
class CleaningOptions:
    remove_headers_footers: bool = True
    edge_lines: int = 3  # lines examined at the top/bottom of each page
    min_repeat_pages: int = 3
    repeat_ratio: float = 0.5  # share of pages a line must appear on to be a running header
    remove_page_numbers: bool = True
    remove_notices: bool = True  # confidentiality lines repeated at least twice
    fix_hyphenation: bool = True
    reflow_paragraphs: bool = True  # join soft line breaks inside paragraphs
    detect_language: bool = True


# --------------------------------------------------------------------------- text level


def normalize_text(text: str) -> str:
    """NFC, strip zero-width/control chars, unify spaces and newlines (newlines are kept)."""
    text = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH)
    text = _CONTROL_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = []
    for ln in text.split("\n"):
        indent = " " * (len(ln) - len(ln.lstrip(" ")))  # keeps nested-list indentation
        lines.append(indent + _HSPACE_RE.sub(" ", ln.strip()))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def fix_hyphenation(text: str) -> str:
    """'procé-\\ndure' -> 'procédure'."""
    return _HYPHEN_RE.sub("", text)


def clean_text(text: str) -> str:
    return fix_hyphenation(normalize_text(text))


def detect_language(text: str) -> str | None:
    """ISO 639-1 code ('fr', 'en', ...) via langdetect if installed, else an FR/EN heuristic."""
    sample = text[:5000].strip()
    if len(sample) < 20:
        return None
    try:
        import langdetect  # type: ignore[import-untyped]

        langdetect.DetectorFactory.seed = 0
        return str(langdetect.detect(sample)).split("-")[0]
    except ImportError:
        pass
    except Exception:  # LangDetectException on undecidable text
        pass
    words = [w.lower() for w in _WORD_RE.findall(sample)]
    fr = sum(w in _FR_WORDS for w in words)
    en = sum(w in _EN_WORDS for w in words)
    if max(fr, en) < 3:
        return None
    return "fr" if fr >= en else "en"


# --------------------------------------------------------------------------- repeated lines


_COUNTER_RE = re.compile(r"(?:\b(?:page|p\.)\s*\d+(?:\s*(?:sur|/|of)\s*\d+)?|(?<=\s)\d{1,4})\s*$|^\d{1,4}\s")


def _key(line: str) -> str:
    """Comparison key: lower-case, page counters ('Page 3 sur 9', trailing/leading number) masked."""
    line = re.sub(r"\s+", " ", line.lower()).strip()
    return _COUNTER_RE.sub("#", line).strip()


def _lines_of(blocks: list[Block]) -> dict[int, list[str]]:
    return {i: b.text.split("\n") for i, b in enumerate(blocks) if b.type not in _NON_TEXT_BLOCKS}


def _repeated_edge_removals(
    blocks: list[Block], opts: CleaningOptions
) -> tuple[set[tuple[int, int]], int]:
    """(block_idx, line_idx) of running headers/footers and page-number lines."""
    pages: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for bi, lines in _lines_of(blocks).items():
        page = blocks[bi].page
        if page is None:
            continue
        for li, line in enumerate(lines):
            if line.strip():
                pages[page].append((bi, li, line))
    if not pages:
        return set(), 0
    n = opts.edge_lines
    edges: dict[int, list[tuple[int, int, str]]] = {}
    for page, items in pages.items():
        edges[page] = items[:n] + [x for x in items[-n:] if x not in items[:n]]
    removals: set[tuple[int, int]] = set()
    if opts.remove_page_numbers:
        for items in pages.values():
            for bi, li, line in [*items[:2], *items[-2:]]:
                if _PAGE_NUM_RE.match(line):
                    removals.add((bi, li))
    if opts.remove_headers_footers and len(pages) >= opts.min_repeat_pages:
        counts: dict[str, set[int]] = defaultdict(set)
        for page, items in edges.items():
            for _, _, line in items:
                if k := _key(line):
                    counts[k].add(page)
        threshold = max(opts.min_repeat_pages, math.ceil(opts.repeat_ratio * len(pages)))
        repeated = {k for k, p in counts.items() if len(p) >= threshold}
        for items in edges.values():
            removals.update((bi, li) for bi, li, line in items if _key(line) in repeated)
    return removals, len(removals)


def _repeated_notices(blocks: list[Block]) -> set[str]:
    counts: dict[str, int] = defaultdict(int)
    for lines in _lines_of(blocks).values():
        for line in lines:
            if len(line) <= 200 and _NOTICE_RE.search(line):
                counts[_key(line)] += 1
    return {k for k, c in counts.items() if c >= 2}


# --------------------------------------------------------------------------- document level


def clean_document(parsed: ParsedDocument, options: CleaningOptions | None = None) -> ParsedDocument:
    """Return a cleaned copy (heading paths and markdown rebuilt, language detected)."""
    opts = options or CleaningOptions()
    blocks = list(parsed.blocks) or parse_markdown(parsed.markdown)
    blocks = [
        b.model_copy(
            update={
                "text": unicodedata.normalize("NFC", b.text)
                if b.type is BlockType.CODE
                else normalize_text(b.text)
            }
        )
        for b in blocks
    ]

    removals, removed = _repeated_edge_removals(blocks, opts)
    notices = _repeated_notices(blocks) if opts.remove_notices else set()
    cleaned: list[Block] = []
    for bi, b in enumerate(blocks):
        text = b.text
        if b.type not in _NON_TEXT_BLOCKS:
            lines = text.split("\n")
            kept = [
                ln
                for li, ln in enumerate(lines)
                if (bi, li) not in removals and not (notices and _key(ln) in notices)
            ]
            removed += len(lines) - len(kept)
            text = "\n".join(kept)
            if opts.fix_hyphenation:
                text = fix_hyphenation(text)
            if opts.reflow_paragraphs and b.type is BlockType.PARAGRAPH:
                text = re.sub(r"\s*\n\s*", " ", text)
            text = text.strip()
        if text.strip():
            cleaned.append(b.model_copy(update={"text": text}))

    cleaned = assign_heading_paths(cleaned)
    language = parsed.language
    if opts.detect_language and not language:
        language = detect_language(" ".join(b.text for b in cleaned if b.type is not BlockType.CODE))
    out = build_parsed(
        cleaned,
        title=normalize_text(parsed.title) if parsed.title else None,
        language=language,
        page_count=parsed.page_count,
        metadata={**parsed.metadata, "cleaning": {"removed_lines": removed}},
    )
    return out
