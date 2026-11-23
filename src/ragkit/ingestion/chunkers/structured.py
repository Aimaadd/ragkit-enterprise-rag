"""Structure-aware chunker (spec 6.4).

* sections follow the heading hierarchy; blocks are packed up to ``target_tokens``;
* tables and numbered lists are never split (an oversized table is split by rows with its header
  repeated; an oversized list at item boundaries);
* every FAQ ``QA`` block is its own chunk;
* consecutive chunks of one section overlap by trailing sentences (``overlap_tokens``);
* content is prefixed with ``"{title} | {section_path}\\n\\n"``; ``token_count`` includes the prefix.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any

from ragkit.core.interfaces import Chunker
from ragkit.core.models import Block, BlockType, Chunk, DocumentRecord, ParsedDocument
from ragkit.core.registry import register
from ragkit.core.tokens import count_tokens
from ragkit.ingestion.parsers._markdown import (
    assign_heading_paths,
    make_table,
    parse_markdown,
    parse_table,
    split_list_items,
    split_sentences,
)

_FENCE_OPEN = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
PATH_SEP = " > "


@dataclass
class _Unit:
    text: str
    tokens: int
    path: tuple[str, ...]
    page: int | None
    btype: BlockType
    atomic: bool = False  # never merged mid-way / no overlap derived from it
    cont: bool = False  # sentence continuing the previous unit's paragraph
    seed: bool = False  # overlap text copied from the previous chunk


@dataclass
class _Limits:
    target: int
    max: int


def _split_words(text: str, limit: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    per_word = max(count_tokens(text) / len(words), 0.5)
    n = max(int(limit / per_word), 1)
    return [" ".join(words[i : i + n]) for i in range(0, len(words), n)]


@register("chunker", "structured")
class StructuredChunker(Chunker):
    def __init__(
        self,
        target_tokens: int = 500,
        min_tokens: int = 80,
        max_tokens: int = 800,
        overlap_tokens: int = 60,
        prefix_with_title: bool = True,
        keep_tables_whole: bool = True,
        summary_min_tokens: int = 3000,
    ) -> None:
        self.target_tokens = target_tokens
        self.min_tokens = min(min_tokens, target_tokens)
        self.max_tokens = max(max_tokens, target_tokens)
        self.overlap_tokens = max(overlap_tokens, 0)
        self.prefix_with_title = prefix_with_title
        self.keep_tables_whole = keep_tables_whole
        self.summary_min_tokens = summary_min_tokens  # read by the enrichment step

    async def chunk(self, document: DocumentRecord, parsed: ParsedDocument) -> list[Chunk]:
        return await asyncio.to_thread(self._chunk_sync, document, parsed)

    # ------------------------------------------------------------------ helpers

    def _prefix(self, title: str, section_path: str) -> str:
        if not self.prefix_with_title:
            return ""
        head, sep, rest = section_path.partition(PATH_SEP)
        if head.strip().casefold() == title.casefold():  # H1 repeating the title
            section_path = rest if sep else ""
        if title and section_path:
            return f"{title} | {section_path}\n\n"
        if title or section_path:
            return f"{title or section_path}\n\n"
        return ""

    def _limits(self, title: str, path: tuple[str, ...]) -> _Limits:
        overhead = min(count_tokens(self._prefix(title, PATH_SEP.join(path))), self.max_tokens // 4)
        return _Limits(max(self.target_tokens - overhead, 20), max(self.max_tokens - overhead, 40))

    @staticmethod
    def _heading_line(path: tuple[str, ...]) -> str:
        return f"{'#' * min(len(path), 6)} {path[-1]}"

    # ------------------------------------------------------------------ block -> units

    def _expand(self, block: Block, path: tuple[str, ...], lim: _Limits) -> list[_Unit]:
        text = block.text.strip()
        if not text:
            return []
        t = count_tokens(text)

        def unit(body: str, **kw: Any) -> _Unit:
            return _Unit(body, count_tokens(body), path, block.page, block.type, **kw)

        if block.type is BlockType.TABLE:
            cap = lim.max if self.keep_tables_whole else lim.target
            if t <= cap:
                return [unit(text, atomic=True)]
            return self._split_table(text, unit, lim)
        if block.type is BlockType.LIST:
            if t <= lim.max:
                return [unit(text, atomic=True)]
            return self._pack_pieces(split_list_items(text), "\n", unit, lim)
        if block.type is BlockType.CODE:
            if t <= lim.max:
                return [unit(text, atomic=True)]
            return self._split_code(text, unit, lim)
        if block.type is BlockType.QA:
            if t <= lim.max:
                return [unit(text, atomic=True)]
            return self._split_qa(text, unit, lim)
        # paragraph / image
        if t <= lim.max:
            return [unit(text)]
        units: list[_Unit] = []
        for sentence in split_sentences(text):
            parts = _split_words(sentence, lim.target) if count_tokens(sentence) > lim.max else [sentence]
            units.extend(unit(p, cont=bool(units) or j > 0) for j, p in enumerate(parts))
        return units

    def _split_qa(self, text: str, unit: Any, lim: _Limits) -> list[_Unit]:
        """Oversized FAQ answer: pieces each repeat the question."""
        question, _, answer = text.partition("\nR:")
        pieces: list[str] = []
        for sentence in split_sentences(answer):
            if count_tokens(sentence) > lim.max:
                pieces.extend(_split_words(sentence, lim.target))
            else:
                pieces.append(sentence)
        budget = _Limits(max(lim.target - count_tokens(question) - 2, 20), lim.max)
        packed = self._pack_pieces(pieces, " ", unit, budget)
        return [unit(f"{question}\nR: {u.text.strip()}", atomic=True) for u in packed] or [
            unit(text, atomic=True)
        ]

    def _pack_pieces(self, pieces: list[str], sep: str, unit: Any, lim: _Limits) -> list[_Unit]:
        out: list[_Unit] = []
        buf: list[str] = []
        for piece in pieces:
            if buf and count_tokens(sep.join([*buf, piece])) > lim.target:
                out.append(unit(sep.join(buf), atomic=True))
                buf = []
            buf.append(piece)
        if buf:
            out.append(unit(sep.join(buf), atomic=True))
        return out

    def _split_table(self, text: str, unit: Any, lim: _Limits) -> list[_Unit]:
        header, rows = parse_table(text)
        out: list[_Unit] = []
        buf: list[list[str]] = []
        for row in rows:
            if buf and count_tokens(make_table(header, [*buf, row])) > lim.target:
                out.append(unit(make_table(header, buf), atomic=True))
                buf = []
            buf.append(row)
        if buf or not out:
            out.append(unit(make_table(header, buf), atomic=True))
        return out

    def _split_code(self, text: str, unit: Any, lim: _Limits) -> list[_Unit]:
        lines = text.split("\n")
        m = _FENCE_OPEN.match(lines[0]) if lines else None
        fence, info = (m.group(1), m.group(2)) if m else ("```", "")
        body = lines[1:-1] if m and len(lines) > 1 and lines[-1].strip().startswith(fence[:3]) else lines
        wrap = lambda ls: "\n".join([f"{fence}{info}", *ls, fence])  # noqa: E731
        out: list[_Unit] = []
        buf: list[str] = []
        for line in body:
            if buf and count_tokens(wrap([*buf, line])) > lim.target:
                out.append(unit(wrap(buf), atomic=True))
                buf = []
            buf.append(line)
        if buf:
            out.append(unit(wrap(buf), atomic=True))
        return out

    # ------------------------------------------------------------------ packing

    def _overlap_seed(self, last: list[_Unit], nxt: _Unit, lim: _Limits) -> _Unit | None:
        budget = min(self.overlap_tokens, lim.target // 3)
        if budget <= 0 or nxt.atomic or nxt.btype is not BlockType.PARAGRAPH:
            return None
        sentences: list[str] = []
        used = 0
        stop = False
        for u in reversed(last):
            if u.atomic or u.seed or u.btype is not BlockType.PARAGRAPH or u.path != nxt.path:
                break
            for s in reversed(split_sentences(u.text)):
                t = count_tokens(s)
                if used + t > budget:
                    stop = True
                    break
                sentences.insert(0, s)
                used += t
            if stop:
                break
        if not sentences:
            return None
        text = " ".join(sentences)
        return _Unit(text, count_tokens(text), nxt.path, nxt.page, BlockType.PARAGRAPH, seed=True)

    @staticmethod
    def _mergeable(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
        """Sibling sections (same non-empty parent) or parent/child sections."""
        if not a or not b:
            return a == b
        siblings = len(a) > 1 and a[:-1] == b[:-1]
        nested = a == b[: len(a)] or b == a[: len(b)]
        return siblings or nested

    def _pack(self, blocks: list[Block], title: str) -> list[list[_Unit]]:
        drafts: list[list[_Unit]] = []
        cur: list[_Unit] = []
        cur_tokens = 0

        def flush() -> list[_Unit]:
            nonlocal cur, cur_tokens
            done, cur, cur_tokens = cur, [], 0
            if done:
                drafts.append(done)
            return done

        for block in blocks:
            if block.type is BlockType.HEADING or not block.text.strip():
                continue
            path = tuple(block.heading_path)
            lim = self._limits(title, path)
            if block.type is BlockType.QA:
                flush()
                drafts.extend([u] for u in self._expand(block, path, lim))
                continue
            for u in self._expand(block, path, lim):
                if cur:
                    ulim = self._limits(title, cur[0].path)
                    mx = min(lim.max, ulim.max)
                    tgt = min(lim.target, ulim.target)
                    extra = 0
                    if cur[-1].path != u.path and u.path:
                        extra = count_tokens(self._heading_line(u.path))
                    total = cur_tokens + u.tokens + extra
                    same_section = cur[-1].path == u.path
                    if total > mx:
                        flush_it = True
                    elif same_section:
                        flush_it = total > tgt and cur_tokens >= self.min_tokens
                    else:
                        flush_it = not (
                            cur_tokens < self.min_tokens
                            or (self._mergeable(cur[-1].path, u.path) and total <= tgt)
                        )
                    if flush_it:
                        last = flush()
                        seed = self._overlap_seed(last, u, lim) if same_section else None
                        if seed and seed.tokens + u.tokens <= lim.max:
                            cur, cur_tokens = [seed], seed.tokens
                if cur and cur[-1].path != u.path and u.path:
                    cur_tokens += count_tokens(self._heading_line(u.path))
                cur.append(u)
                cur_tokens += u.tokens
        flush()
        return drafts

    # ------------------------------------------------------------------ output

    def _render(self, units: list[_Unit]) -> tuple[str, str, int | None, list[str]]:
        parts: list[str] = []
        prev: _Unit | None = None
        for u in units:
            if prev is not None:
                if u.path != prev.path and u.path:
                    parts.append("\n\n" + self._heading_line(u.path) + "\n\n")
                else:
                    parts.append(" " if u.cont else "\n\n")
            parts.append(u.text)
            prev = u
        paths = [u.path for u in units]
        common = list(paths[0])
        for p in paths[1:]:
            n = 0
            while n < min(len(common), len(p)) and common[n] == p[n]:
                n += 1
            common = common[:n]
        section = list(common or paths[0])
        page = next((u.page for u in units if u.page is not None), None)
        types = sorted({u.btype.value for u in units if not u.seed})
        return "".join(parts), PATH_SEP.join(section), page, types

    def _chunk_sync(self, document: DocumentRecord, parsed: ParsedDocument) -> list[Chunk]:
        blocks = parsed.blocks or parse_markdown(parsed.markdown)
        if not any(b.heading_path for b in blocks) and any(
            b.type is BlockType.HEADING for b in blocks
        ):
            blocks = assign_heading_paths(blocks)
        title = (document.title or parsed.title or "").strip()
        chunks: list[Chunk] = []
        for units in self._pack(list(blocks), title):
            body, section_path, page, types = self._render(units)
            if not body.strip():
                continue
            content = self._prefix(title, section_path) + body
            chunks.append(
                Chunk(
                    document_id=document.id,
                    chunk_index=len(chunks),
                    content=content,
                    section_path=section_path or None,
                    page=page,
                    token_count=count_tokens(content),
                    metadata={"block_types": types},
                )
            )
        return chunks


__all__ = ["PATH_SEP", "StructuredChunker"]
