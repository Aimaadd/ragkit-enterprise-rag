"""Server-side citation verification (spec 9.5): every [n] must map to a provided excerpt."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ragkit.core.models import Citation, RetrievedChunk

# [1]  [1, 2]  [1;2]  [2-4]  — adjacent groups ([1][2]) are matched one by one
_GROUP_RE = re.compile(r"[ \t]*\[\s*(\d{1,3}(?:\s*(?:[,;]|[-–])\s*\d{1,3})*)\s*\]")
_SPLIT_RE = re.compile(r"\s*([,;])\s*")
MAX_RANGE = 10
SNIPPET_CHARS = 240


@dataclass
class CitationReport:
    text: str  # answer with invalid indices removed and valid groups normalized to [n][m]
    citations: list[Citation] = field(default_factory=list)  # ordered by first appearance
    invalid_indices: list[int] = field(default_factory=list)

    @property
    def has_valid(self) -> bool:
        return bool(self.citations)


def _expand(group: str) -> list[int]:
    out: list[int] = []
    for part in _SPLIT_RE.split(group):
        if part in (",", ";") or not part.strip():
            continue
        m = re.fullmatch(r"\s*(\d+)\s*[-–]\s*(\d+)\s*", part)
        if m and 0 <= int(m[2]) - int(m[1]) <= MAX_RANGE:
            out.extend(range(int(m[1]), int(m[2]) + 1))
        else:
            out.extend(int(n) for n in re.findall(r"\d+", part))
    return out


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def make_citation(
    index: int, chunk: RetrievedChunk, snippet_chars: int = SNIPPET_CHARS
) -> Citation:
    return Citation(
        index=index,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        title=chunk.title,
        url=chunk.url,
        version=chunk.version,
        section_path=chunk.section_path,
        page=chunk.page,
        snippet=snippet(chunk.content, snippet_chars),
    )


def extract_citations(
    answer: str,
    chunks: Sequence[RetrievedChunk],
    *,
    strip_invalid: bool = True,
    strip: bool = True,
    snippet_chars: int = SNIPPET_CHARS,
) -> CitationReport:
    """Validate ``[n]`` markers against ``chunks`` (``chunks[0]`` is ``[1]``)."""
    valid_order: list[int] = []
    invalid: list[int] = []

    def repl(match: re.Match[str]) -> str:
        keep: list[int] = []
        for n in _expand(match.group(1)):
            if 1 <= n <= len(chunks):
                if n not in keep:
                    keep.append(n)
                if n not in valid_order:
                    valid_order.append(n)
            elif n not in invalid:
                invalid.append(n)
        if not strip_invalid:
            return match.group(0)
        return _render(keep, match) if keep else ""

    text = _GROUP_RE.sub(repl, answer)
    return CitationReport(
        text=(text.strip() if strip else text) if strip_invalid else answer,
        citations=[make_citation(n, chunks[n - 1], snippet_chars) for n in valid_order],
        invalid_indices=invalid,
    )


def _render(keep: list[int], match: re.Match[str]) -> str:
    lead = " " if match.group(0)[:1] in " \t" else ""
    return lead + "".join(f"[{n}]" for n in keep)


def sources_as_citations(chunks: Sequence[RetrievedChunk]) -> list[Citation]:
    """One citation per distinct chunk (used by degraded mode and ``append_sources``)."""
    return [make_citation(i, c) for i, c in enumerate(chunks, 1)]


def format_sources(citations: Sequence[Citation], header: str = "Sources :") -> str:
    lines = []
    for c in citations:
        parts = [c.title or "Document", *(p for p in (c.version, c.section_path, c.url) if p)]
        lines.append(f"[{c.index}] " + " — ".join(parts))
    return header + "\n" + "\n".join(lines)
