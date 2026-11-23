"""Fixed token-window chunker: the baseline for A/B evaluation against ``structured``."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from ragkit.core.interfaces import Chunker
from ragkit.core.models import Chunk, DocumentRecord, ParsedDocument
from ragkit.core.registry import register
from ragkit.core.tokens import count_tokens


@register("chunker", "fixed")
class FixedChunker(Chunker):
    """Sliding window over the document text, ignoring structure.

    Accepts (and ignores) the other chunkers' options so one options dict can be swapped.
    """

    def __init__(
        self,
        target_tokens: int = 500,
        overlap_tokens: int = 60,
        prefix_with_title: bool = False,
        **_ignored: Any,
    ) -> None:
        self.target_tokens = max(target_tokens, 1)
        self.overlap_tokens = min(max(overlap_tokens, 0), self.target_tokens - 1)
        self.prefix_with_title = prefix_with_title
        self.summary_min_tokens = int(_ignored.get("summary_min_tokens", 3000))

    async def chunk(self, document: DocumentRecord, parsed: ParsedDocument) -> list[Chunk]:
        return await asyncio.to_thread(self._chunk_sync, document, parsed)

    def _chunk_sync(self, document: DocumentRecord, parsed: ParsedDocument) -> list[Chunk]:
        text = parsed.markdown.strip()
        words = list(re.finditer(r"\S+", text))
        if not words:
            return []
        per_word = max(count_tokens(text) / len(words), 0.5)
        window = max(int(self.target_tokens / per_word), 1)
        overlap = int(self.overlap_tokens / per_word)
        step = max(window - overlap, 1)
        title = (document.title or parsed.title or "").strip()
        prefix = f"{title}\n\n" if self.prefix_with_title and title else ""
        chunks: list[Chunk] = []
        for start in range(0, len(words), step):
            end = min(start + window, len(words))
            content = prefix + text[words[start].start() : words[end - 1].end()]
            chunks.append(
                Chunk(
                    document_id=document.id,
                    chunk_index=len(chunks),
                    content=content,
                    token_count=count_tokens(content),
                )
            )
            if end == len(words):
                break
        return chunks
