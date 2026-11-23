"""Context assembly: numbered excerpts, token budget, lost-in-the-middle ordering."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ragkit.core.models import RetrievedChunk
from ragkit.core.tokens import count_tokens

DEFAULT_CONTEXT_TOKENS = 6000
MIN_PARTIAL_TOKENS = 80

# Prevents an excerpt (or the question) from closing our delimiters and escaping the data zone.
_DELIMITER_RE = re.compile(r"</?\s*(?:extraits?|question)\b[^>]*>", re.I)


def sanitize(text: str) -> str:
    return _DELIMITER_RE.sub("", text)


@dataclass
class ContextBundle:
    """Excerpts shown to the LLM. ``chunks[i]`` is cited as ``[i + 1]``."""

    text: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    dropped: int = 0  # chunks left out by the token budget


def lost_in_the_middle(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Best first, second best last, weakest in the middle (input sorted best-first)."""
    left = list(chunks[0::2])
    right = list(chunks[1::2])
    return left + right[::-1]


def _version_label(version: str) -> str:
    return version if version.lower().startswith(("v", "version")) else f"v{version}"


def excerpt_header(n: int, chunk: RetrievedChunk) -> str:
    parts = [chunk.title or "Document sans titre"]
    if chunk.version:
        parts.append(_version_label(chunk.version))
    if chunk.document_date:
        parts.append(chunk.document_date.isoformat())
    if chunk.section_path:
        parts.append(chunk.section_path)
    if chunk.url:
        parts.append(chunk.url)
    return f"[{n}] " + " — ".join(sanitize(p) for p in parts)


def format_excerpt(n: int, chunk: RetrievedChunk) -> str:
    return f'<extrait id="{n}">\n{excerpt_header(n, chunk)}\n{sanitize(chunk.content).strip()}\n</extrait>'


def _truncate(text: str, tokens: int, budget: int) -> str:
    cut = text[: max(0, int(len(text) * budget / max(tokens, 1)))]
    cut = cut.rsplit(None, 1)[0] if " " in cut else cut
    return cut.rstrip() + " […]"


def fit_budget(
    chunks: Sequence[RetrievedChunk], max_tokens: int
) -> tuple[list[RetrievedChunk], int]:
    """Keep best-ranked chunks until the budget is spent; truncate the last one if worthwhile."""
    kept: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        cost = count_tokens(chunk.content) + 40  # header + tags
        if used + cost <= max_tokens:
            kept.append(chunk)
            used += cost
            continue
        room = max_tokens - used - 40
        if not kept:
            room = max(room, MIN_PARTIAL_TOKENS)  # never return an empty context
        if room >= MIN_PARTIAL_TOKENS:
            kept.append(
                chunk.model_copy(
                    update={"content": _truncate(chunk.content, count_tokens(chunk.content), room)}
                )
            )
        break
    return kept, len(chunks) - len(kept)


def build_context(
    chunks: Sequence[RetrievedChunk],
    *,
    max_tokens: int = DEFAULT_CONTEXT_TOKENS,
    lost_in_the_middle_order: bool = True,
) -> ContextBundle:
    """``chunks`` must be sorted best-first (as returned by the retriever)."""
    kept, dropped = fit_budget(chunks, max_tokens)
    ordered = lost_in_the_middle(kept) if lost_in_the_middle_order else kept
    body = "\n".join(format_excerpt(i, c) for i, c in enumerate(ordered, 1))
    return ContextBundle(text=f"<extraits>\n{body}\n</extraits>", chunks=ordered, dropped=dropped)
