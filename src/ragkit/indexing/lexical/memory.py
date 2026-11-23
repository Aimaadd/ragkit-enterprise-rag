from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from ragkit.core.interfaces import LexicalIndex
from ragkit.core.models import DocumentStatus, IndexedChunk, ScoredChunk, SearchFilters
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.indexing._common import chunk_matches, to_scored
from ragkit.indexing._persist import Debouncer, atomic_write
from ragkit.indexing.text import Analyzer

log = get_logger(__name__)


@register("lexical_index", "memory")
class MemoryLexicalIndex(LexicalIndex):
    """In-process BM25 (``k1=1.2``, ``b=0.75``) over :mod:`ragkit.indexing.text` analysis.

    ``synonyms`` is an inline dict/list or a path to a YAML glossary; it expands the *query*
    (``rh`` also searches ``ressources humaines``). ``language`` is ``fr`` | ``en`` | ``none``.
    ``persist_path`` stores the records as JSON (atomic writes, debounced, reloaded when
    another process changes the file); terms are recomputed at load time.
    """

    def __init__(
        self,
        persist_path: str | None = None,
        language: str = "fr",
        synonyms: Any = None,
        k1: float = 1.2,
        b: float = 0.75,
        save_debounce: float = 2.0,
        reload_on_change: bool = True,
    ):
        self.path = Path(persist_path).expanduser() if persist_path else None
        self.analyzer = Analyzer(language, synonyms)
        self.k1, self.b = k1, b
        self.reload_on_change = reload_on_change
        self._debounce = Debouncer(self._prepare_save, save_debounce)
        self._stamp: tuple[int, int] | None = None
        self._reset()

    def _reset(self) -> None:
        self._records: dict[UUID, IndexedChunk] = {}
        self._tf: dict[UUID, Counter[str]] = {}
        self._len: dict[UUID, int] = {}
        self._postings: dict[str, dict[UUID, int]] = {}
        self._by_doc: dict[UUID, set[UUID]] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self._records)

    # -- persistence

    def _file_stamp(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self.path) if self.path else None
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size) if st else None

    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        stamp = self._file_stamp()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self._reset()
        for raw in data.get("records", []):
            self._add(IndexedChunk.model_validate(raw))
        self._stamp = stamp
        log.info("memory lexical index: loaded %d chunks from %s", len(self), self.path)

    def _prepare_save(self):
        payload = json.dumps(
            {"version": 1, "records": [r.model_dump(mode="json") for r in self._records.values()]},
            ensure_ascii=False,
        ).encode("utf-8")
        path = self.path

        def write() -> None:
            assert path is not None
            atomic_write(path, lambda fh: fh.write(payload))  # type: ignore[attr-defined]
            self._stamp = self._file_stamp()

        return write

    def _touch(self) -> None:
        if self.path:
            self._debounce.touch()

    def _maybe_reload(self) -> None:
        if (
            self.path
            and self.reload_on_change
            and not self._debounce.dirty
            and (stamp := self._file_stamp()) is not None
            and stamp != self._stamp
        ):
            try:
                self._load()
            except Exception:
                log.exception("Could not reload %s", self.path)

    async def startup(self) -> None:
        self._load()

    async def aclose(self) -> None:
        if self.path:
            await self._debounce.flush()

    # -- index maintenance

    def _add(self, chunk: IndexedChunk) -> None:
        if chunk.id in self._records:
            self._remove(chunk.id)
        rec = chunk.model_copy(update={"embedding": None})
        tf = Counter(self.analyzer.tokens(rec.content))
        self._records[rec.id] = rec
        self._tf[rec.id] = tf
        n = sum(tf.values())
        self._len[rec.id] = n
        self._total_len += n
        for term, count in tf.items():
            self._postings.setdefault(term, {})[rec.id] = count
        self._by_doc.setdefault(rec.document_id, set()).add(rec.id)

    def _remove(self, chunk_id: UUID) -> None:
        rec = self._records.pop(chunk_id)
        for term in self._tf.pop(chunk_id):
            posting = self._postings[term]
            del posting[chunk_id]
            if not posting:
                del self._postings[term]
        self._total_len -= self._len.pop(chunk_id)
        self._by_doc.get(rec.document_id, set()).discard(chunk_id)

    async def ensure_schema(self) -> None:
        return None

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        for c in chunks:
            self._add(c)
        self._touch()

    async def delete_document(self, document_id: UUID) -> None:
        for cid in list(self._by_doc.pop(document_id, ())):
            self._remove(cid)
        self._touch()

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        for cid in self._by_doc.get(document_id, ()):
            self._records[cid] = self._records[cid].model_copy(
                update={"acl": list(acl), "status": status}
            )
        self._touch()

    # -- search

    async def search(self, query: str, filters: SearchFilters, k: int) -> list[ScoredChunk]:
        self._maybe_reload()
        n_docs = len(self._records)
        terms = self.analyzer.query_terms(query)
        if n_docs == 0 or not terms or k <= 0:
            return []
        avg_len = self._total_len / n_docs or 1.0
        scores: dict[UUID, float] = {}
        for term in terms:
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (n_docs - len(posting) + 0.5) / (len(posting) + 0.5))
            for cid, tf in posting.items():
                norm = self.k1 * (1 - self.b + self.b * self._len[cid] / avg_len)
                scores[cid] = scores.get(cid, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        out: list[ScoredChunk] = []
        for cid, score in ranked:
            rec = self._records[cid]
            if chunk_matches(rec, filters):
                out.append(to_scored(rec, score))
                if len(out) >= k:
                    break
        return out
