"""Shared block / markdown utilities used by every parser and the chunkers.

Conventions (all parsers follow them):

* ``Block.text`` of a HEADING is the plain title (no ``#``); the markdown rendering adds
  the hashes from ``Block.level``.
* ``Block.heading_path`` is the path of the section the block belongs to; for a HEADING it
  includes the heading itself (``["Chapitre 1", "1.2 Délais"]``).
* A QA block is normalised to ``"Q: <question>\\nR: <answer>"``.
* ``ParsedDocument.markdown`` is always ``blocks_to_markdown(blocks)``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Any

from ragkit.core.models import Block, BlockType, ParsedDocument

_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_ATX_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_RE = re.compile(r"^(\s*)([-*+•▪●◦]|\d{1,3}[.)])\s+(\S.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_HR_RE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_SETEXT_RE = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_IMAGE_RE = re.compile(r"^\s*!\[([^\]]*)\]\([^)]*\)\s*$")
_NUMBERED_RE = re.compile(r"^\s*\d{1,3}[.)]\s+")
_SENTENCE_RE = re.compile(r"(?<=[.!?…])[\"')»\]]*\s+(?=[\"'(«\[]?[A-ZÀ-ÖØ-Ý0-9])|\n+")

# FAQ markers: "Q:", "Question :", "**Question**", "**Q :**" / "R:", "A:", "Réponse :", "**Réponse**"
_Q_WORDS = r"(?:Q|Question)"
_A_WORDS = r"(?:R|A|Réponse|Reponse|Rép|Rep|Answer)"


def _marker(words: str) -> re.Pattern[str]:
    return re.compile(
        rf"^\s*(?:(?:\*\*|__)\s*{words}\s*\d*\s*[:：]?\s*(?:\*\*|__)\s*[:：]?\s*"
        rf"|{words}\s*\d*\s*[:：]\s*)(?P<t>.*)$",
        re.S | re.I,
    )


_Q_RE = _marker(_Q_WORDS)
_A_RE = _marker(_A_WORDS)


# --------------------------------------------------------------------------- text helpers


def decode_text(content: bytes) -> str:
    """Decode bytes as UTF-8 (BOM aware), falling back to cp1252 then lossy UTF-8."""
    if content.startswith(b"\xef\xbb\xbf"):
        content = content[3:]
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16", errors="replace")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        try:
            return content.decode("cp1252")
        except UnicodeDecodeError:
            return content.decode("utf-8", errors="replace")


def split_sentences(text: str) -> list[str]:
    """Rough multilingual sentence splitter (keeps terminal punctuation)."""
    parts = [p.strip() for p in _SENTENCE_RE.split(text)]
    return [p for p in parts if p]


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def escape_cell(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- tables


def make_table(header: Sequence[Any], rows: Iterable[Sequence[Any]]) -> str:
    """Render a markdown table; rows are padded/truncated to the header width."""
    width = max(len(header), 1)
    cells = [escape_cell(h) for h in header] or [""]
    lines = [
        "| " + " | ".join(cells) + " |",
        "|" + "|".join([" --- "] * width) + "|",
    ]
    for row in rows:
        r = [escape_cell(c) for c in row][:width]
        r += [""] * (width - len(r))
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)]


def parse_table(text: str) -> tuple[list[str], list[list[str]]]:
    """Inverse of ``make_table``: (header cells, data rows)."""
    lines = [ln for ln in text.strip().split("\n") if ln.strip()]
    if not lines:
        return [], []
    header = _split_row(lines[0])
    body = lines[2:] if len(lines) > 1 and _TABLE_SEP_RE.match(lines[1]) else lines[1:]
    return header, [_split_row(ln) for ln in body]


def table_blocks_from_rows(
    rows: Sequence[Sequence[Any]],
    *,
    rows_per_table: int = 40,
    page: int | None = None,
) -> list[Block]:
    """First row = header. Large tables become several TABLE blocks, header repeated."""
    rows = [list(r) for r in rows]
    if not rows:
        return []
    header, data = rows[0], rows[1:]
    size = max(rows_per_table, 1)
    groups = [data[i : i + size] for i in range(0, len(data), size)] or [[]]
    return [
        Block(type=BlockType.TABLE, text=make_table(header, g), page=page) for g in groups
    ]


# --------------------------------------------------------------------------- lists


def is_numbered_list(text: str) -> bool:
    return bool(_NUMBERED_RE.match(text.lstrip("\n")))


def split_list_items(text: str) -> list[str]:
    """Split a list block into top-level items (nested lines stay with their parent)."""
    items: list[list[str]] = []
    for line in text.split("\n"):
        m = _LIST_RE.match(line)
        if (m and not m.group(1)) or not items:
            items.append([line])
        else:
            items[-1].append(line)
    return [item for it in items if (item := "\n".join(it).rstrip())]


# --------------------------------------------------------------------------- parsing


def _is_table_start(lines: Sequence[str], i: int) -> bool:
    return (
        i + 1 < len(lines)
        and "|" in lines[i]
        and "|" in lines[i + 1]
        and bool(_TABLE_SEP_RE.match(lines[i + 1]))
        and lines[i].strip() != ""
    )


def _starts_block(lines: Sequence[str], i: int) -> bool:
    line = lines[i]
    return bool(
        _FENCE_RE.match(line)
        or _ATX_RE.match(line)
        or _LIST_RE.match(line)
        or _is_table_start(lines, i)
        or _HR_RE.match(line)
        or _IMAGE_RE.match(line)
    )


def parse_markdown(text: str, *, page: int | None = None, detect_faq: bool = True) -> list[Block]:
    """Markdown/plain text -> blocks (headings, paragraphs, lists, tables, code, FAQ)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ").split("\n")
    blocks: list[Block] = []
    n, i = len(lines), 0

    def add(btype: BlockType, body: str, level: int | None = None) -> None:
        blocks.append(Block(type=btype, text=body, level=level, page=page))

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if m := _FENCE_RE.match(line):
            fence = m.group(1)
            j = i + 1
            while j < n and not lines[j].strip().startswith(fence):
                j += 1
            body = lines[i : j + 1] if j < n else [*lines[i:], fence]
            add(BlockType.CODE, "\n".join(body))
            i = j + 1
        elif m := _ATX_RE.match(line):
            add(BlockType.HEADING, m.group(2).strip(), len(m.group(1)))
            i += 1
        elif _is_table_start(lines, i):
            j = i + 2
            while j < n and lines[j].strip() and "|" in lines[j]:
                j += 1
            add(BlockType.TABLE, "\n".join(ln.strip() for ln in lines[i:j]))
            i = j
        elif first := _LIST_RE.match(line):
            ordered = first.group(2)[0].isdigit()
            j = i + 1
            while j < n:
                cur = lines[j]
                if not cur.strip():
                    k = j
                    while k < n and not lines[k].strip():
                        k += 1
                    nxt = _LIST_RE.match(lines[k]) if k < n else None
                    if k < n and (
                        (nxt and (nxt.group(1) or nxt.group(2)[0].isdigit() == ordered))
                        or (not nxt and lines[k].startswith("  "))
                    ):
                        j = k
                        continue
                    break
                item = _LIST_RE.match(cur)
                if item and not item.group(1) and item.group(2)[0].isdigit() != ordered:
                    break
                if item or cur.startswith("  "):
                    j += 1
                elif not _starts_block(lines, j):
                    j += 1  # lazy continuation
                else:
                    break
            add(BlockType.LIST, "\n".join(ln.rstrip() for ln in lines[i:j] if ln.strip()))
            i = j
        elif _HR_RE.match(line):
            i += 1
        elif m := _IMAGE_RE.match(line):
            if m.group(1).strip():
                add(BlockType.IMAGE, m.group(1).strip())
            i += 1
        else:
            j = i + 1
            while j < n and lines[j].strip() and not _starts_block(lines, j):
                if _SETEXT_RE.match(lines[j]) and j == i + 1:
                    break
                j += 1
            if j < n and j == i + 1 and _SETEXT_RE.match(lines[j]) and lines[j].strip():
                add(BlockType.HEADING, line.strip(), 1 if lines[j].strip()[0] == "=" else 2)
                i = j + 1
                continue
            add(BlockType.PARAGRAPH, "\n".join(ln.strip() for ln in lines[i:j]))
            i = j
    if detect_faq:
        blocks = detect_qa(blocks)
    return assign_heading_paths(blocks)


# --------------------------------------------------------------------------- FAQ


def _qa_text(question: str, answer: str) -> str:
    return f"Q: {question.strip()}\nR: {answer.strip()}"


def _split_inline_qa(text: str) -> tuple[str, str] | None:
    """A single paragraph holding both 'Q: ...' and a following 'R: ...' line."""
    lines = text.split("\n")
    for k in range(1, len(lines)):
        am = _A_RE.match("\n".join(lines[k:]))
        qm = _Q_RE.match("\n".join(lines[:k]))
        if am and qm:
            return qm.group("t").strip(), am.group("t").strip()
    return None


def detect_qa(blocks: Sequence[Block]) -> list[Block]:
    """Merge 'Q:/R:' or '**Question**/**Réponse**' paragraph pairs into QA blocks."""
    out: list[Block] = []
    i, n = 0, len(blocks)
    while i < n:
        b = blocks[i]
        if b.type is BlockType.PARAGRAPH:
            inline = _split_inline_qa(b.text)
            if inline:
                out.append(b.model_copy(update={"type": BlockType.QA, "text": _qa_text(*inline)}))
                i += 1
                continue
            qm = _Q_RE.match(b.text)
            if qm and i + 1 < n and blocks[i + 1].type is BlockType.PARAGRAPH:
                am = _A_RE.match(blocks[i + 1].text)
                if am:
                    parts = [am.group("t").strip()]
                    j = i + 2
                    while j < n and blocks[j].type in (
                        BlockType.LIST,
                        BlockType.TABLE,
                        BlockType.CODE,
                    ):
                        parts.append(blocks[j].text)
                        j += 1
                    out.append(
                        b.model_copy(
                            update={
                                "type": BlockType.QA,
                                "text": _qa_text(qm.group("t"), "\n\n".join(p for p in parts if p)),
                            }
                        )
                    )
                    i = j
                    continue
        out.append(b)
        i += 1
    return out


# --------------------------------------------------------------------------- structure


def assign_heading_paths(blocks: Sequence[Block]) -> list[Block]:
    """Return copies of ``blocks`` with ``heading_path`` set from the heading hierarchy."""
    stack: list[tuple[int, str]] = []
    out: list[Block] = []
    for b in blocks:
        if b.type is BlockType.HEADING:
            level = b.level or 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, b.text.strip()))
        out.append(b.model_copy(update={"heading_path": [t for _, t in stack]}))
    return out


def block_to_markdown(b: Block) -> str:
    if b.type is BlockType.HEADING:
        return f"{'#' * min(max(b.level or 1, 1), 6)} {b.text}"
    if b.type is BlockType.IMAGE:
        return f"![{b.text}]()"
    return b.text


def blocks_to_markdown(blocks: Sequence[Block]) -> str:
    return "\n\n".join(block_to_markdown(b) for b in blocks if b.text.strip()).strip() + "\n"


def build_parsed(
    blocks: Sequence[Block],
    *,
    title: str | None = None,
    language: str | None = None,
    page_count: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Assemble a consistent ParsedDocument (heading paths + markdown derived from blocks)."""
    blocks = assign_heading_paths([b for b in blocks if b.text.strip()])
    if not title:
        title = next((b.text for b in blocks if b.type is BlockType.HEADING), None)
    return ParsedDocument(
        title=title.strip() if title else None,
        markdown=blocks_to_markdown(blocks) if blocks else "",
        blocks=blocks,
        language=language,
        page_count=page_count,
        metadata=metadata or {},
    )
