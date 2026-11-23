from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

import numpy as np

from ragkit.core.interfaces import VectorIndex
from ragkit.core.models import DocumentStatus, IndexedChunk, ScoredChunk, SearchFilters
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.indexing._common import chunk_matches, l2_normalize, to_scored
from ragkit.indexing._persist import Debouncer, atomic_write

log = get_logger(__name__)


@register("vector_index", "memory")
class MemoryVectorIndex(VectorIndex):
    """Exact cosine search over a numpy matrix, filters applied before ranking.

    With ``persist_path`` (a single ``.npz`` holding the matrix and the JSON records, written
    atomically) the index is loaded at ``startup``, saved on ``aclose`` and, debounced
    (``save_debounce`` seconds), after writes. A read-only process picks up changes made by
    another process (``reload_on_change``). Blue/green: if the persisted model/dimension differ
    from ``ensure_schema``'s, the stale content is dropped (re-ingest needed).
    """

    def __init__(
        self,
        persist_path: str | None = None,
        save_debounce: float = 2.0,
        reload_on_change: bool = True,
    ):
        self.path = Path(persist_path).expanduser() if persist_path else None
        self.reload_on_change = reload_on_change
        self._debounce = Debouncer(self._prepare_save, save_debounce)
        self._dim: int | None = None
        self._model: str | None = None
        self._reset()
        self._stamp: tuple[int, int] | None = None

    def _reset(self) -> None:
        self._matrix = np.zeros((0, self._dim or 0), dtype=np.float32)
        self._n = 0
        self._ids: list[UUID] = []
        self._pos: dict[UUID, int] = {}
        self._records: dict[UUID, IndexedChunk] = {}
        self._by_doc: dict[UUID, set[UUID]] = {}

    def __len__(self) -> int:
        return self._n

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
        with np.load(self.path, allow_pickle=False) as data:
            meta = json.loads(bytes(data["meta"]).decode("utf-8"))
            matrix = np.array(data["matrix"], dtype=np.float32)
        self._reset()
        self._dim, self._model = meta.get("dimension"), meta.get("model_name")
        records = [IndexedChunk.model_validate(r) for r in meta["records"]]
        self._matrix = matrix if len(records) else np.zeros((0, self._dim or 0), dtype=np.float32)
        self._n = len(records)
        for i, rec in enumerate(records):
            self._ids.append(rec.id)
            self._pos[rec.id] = i
            self._records[rec.id] = rec
            self._by_doc.setdefault(rec.document_id, set()).add(rec.id)
        self._stamp = stamp
        log.info("memory vector index: loaded %d chunks from %s", self._n, self.path)

    def _prepare_save(self):
        matrix = self._matrix[: self._n].copy()
        meta = json.dumps(
            {
                "model_name": self._model,
                "dimension": self._dim,
                "records": [self._records[i].model_dump(mode="json") for i in self._ids],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        blob = np.frombuffer(meta, dtype=np.uint8)
        path = self.path

        def write() -> None:
            assert path is not None
            atomic_write(path, lambda fh: np.savez(fh, matrix=matrix, meta=blob))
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
            except Exception:  # file being replaced / corrupt: keep serving the old snapshot
                log.exception("Could not reload %s", self.path)

    async def startup(self) -> None:
        self._load()

    async def aclose(self) -> None:
        if self.path:
            await self._debounce.flush()

    # -- VectorIndex

    async def ensure_schema(self, dimension: int, model_name: str) -> None:
        if self._n and (self._dim != dimension or self._model != model_name):
            log.warning(
                "memory vector index holds %s/%s vectors, embedder is %s/%s: dropping them",
                self._model,
                self._dim,
                model_name,
                dimension,
            )
            self._reset()
            self._touch()
        if self._dim != dimension:
            self._matrix = np.zeros((0, dimension), dtype=np.float32)
        self._dim, self._model = dimension, model_name

    def _grow(self, needed: int) -> None:
        if needed > self._matrix.shape[0]:
            cap = max(needed, 2 * self._matrix.shape[0], 64)
            grown = np.zeros((cap, self._dim or 0), dtype=np.float32)
            grown[: self._n] = self._matrix[: self._n]
            self._matrix = grown

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        for c in chunks:
            if c.embedding is None:
                raise ValueError(f"chunk {c.id} has no embedding")
            if self._dim is None:
                self._dim = len(c.embedding)
                self._matrix = np.zeros((0, self._dim), dtype=np.float32)
            if len(c.embedding) != self._dim:
                raise ValueError(
                    f"embedding has {len(c.embedding)} dims, index expects {self._dim}"
                )
            vec = np.asarray(l2_normalize(c.embedding), dtype=np.float32)
            pos = self._pos.get(c.id)
            if pos is None:
                self._grow(self._n + 1)
                pos = self._n
                self._n += 1
                self._ids.append(c.id)
                self._pos[c.id] = pos
            else:
                self._by_doc.get(self._records[c.id].document_id, set()).discard(c.id)
            self._matrix[pos] = vec
            self._records[c.id] = c.model_copy(update={"embedding": None})
            self._by_doc.setdefault(c.document_id, set()).add(c.id)
        self._touch()

    def _remove(self, chunk_id: UUID) -> None:
        pos = self._pos.pop(chunk_id)
        last = self._n - 1
        if pos != last:  # move the last row into the hole
            moved = self._ids[last]
            self._matrix[pos] = self._matrix[last]
            self._ids[pos] = moved
            self._pos[moved] = pos
        self._ids.pop()
        self._n -= 1
        rec = self._records.pop(chunk_id)
        self._by_doc.get(rec.document_id, set()).discard(chunk_id)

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

    async def search(
        self, embedding: Sequence[float], filters: SearchFilters, k: int
    ) -> list[ScoredChunk]:
        self._maybe_reload()
        if len(embedding) != self._dim:
            raise ValueError(f"query has {len(embedding)} dims, index expects {self._dim}")
        if self._n == 0 or k <= 0:
            return []
        rows = [self._pos[cid] for cid, rec in self._records.items() if chunk_matches(rec, filters)]
        if not rows:
            return []
        idx = np.asarray(rows)
        q = np.asarray(l2_normalize(embedding), dtype=np.float32)
        scores = self._matrix[idx] @ q
        top = np.argsort(-scores, kind="stable")[:k]
        return [to_scored(self._records[self._ids[idx[i]]], scores[i]) for i in top]
