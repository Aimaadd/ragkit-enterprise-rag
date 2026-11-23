"""Hybrid retrieval: dense + lexical (ACL-filtered inside the index) -> RRF -> rerank."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import date
from time import perf_counter
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic import BaseModel, Field

from ragkit.core.errors import RetrievalError
from ragkit.core.models import (
    ChatMessage,
    Chunk,
    DocumentStatus,
    RetrievedChunk,
    ScoredChunk,
    SearchFilters,
    User,
)
from ragkit.core.observability import get_logger
from ragkit.core.tokens import count_tokens
from ragkit.retrieval.fusion import rrf_detailed
from ragkit.retrieval.query import FilterInferer, PreparedQuery, QueryProcessor

if TYPE_CHECKING:
    from ragkit.app.container import Services

log = get_logger(__name__)

PARENT_KINDS = ("question", "summary")
RERANK_TIMEOUT = 60.0


class RetrievalResult(BaseModel):
    """Outcome of one retrieval.

    ``candidates``: fused (RRF) chunks before reranking. ``top``: final context chunks, best first.
    ``below_threshold``: the best rerank score is under ``retrieval.min_rerank_score``.
    """

    rewritten_question: str
    candidates: list[RetrievedChunk] = Field(default_factory=list)
    top: list[RetrievedChunk] = Field(default_factory=list)
    below_threshold: bool = False
    queries: list[str] = Field(default_factory=list)
    best_score: float | None = None


async def _gather_ok(coros: Sequence[Awaitable[Any]], what: str) -> list[Any]:
    """Run concurrently; tolerate partial failures, raise only if every one failed."""
    results = await asyncio.gather(*coros, return_exceptions=True)
    ok = [r for r in results if not isinstance(r, BaseException)]
    for r in results:
        if isinstance(r, BaseException):
            log.warning("%s search failed: %s: %s", what, type(r).__name__, r)
    if results and not ok:
        first = next(r for r in results if isinstance(r, BaseException))
        raise RetrievalError(f"{what} search failed: {first}") from first
    return ok


def _canonical_id(hit: ScoredChunk) -> UUID:
    if hit.kind in PARENT_KINDS and hit.parent_id is not None:
        return hit.parent_id
    return hit.chunk_id


class HybridRetriever:
    """Question -> ``RetrievalResult``. ACL filters are always part of the index queries."""

    def __init__(
        self,
        services: Services,
        *,
        filter_inferer: FilterInferer | None = None,
        statuses: Sequence[DocumentStatus] = (DocumentStatus.ACTIVE,),
        today: Callable[[], date] = date.today,
    ):
        self.services = services
        self.settings = services.settings
        self.queries = QueryProcessor(services, filter_inferer=filter_inferer)
        self.statuses = list(statuses)
        self.today = today
        bind = getattr(services.reranker, "bind_services", None)
        if callable(bind):
            bind(services)

    # ------------------------------------------------------------------ public API
    async def search(
        self,
        question: str,
        user: User,
        *,
        history: Sequence[ChatMessage] = (),
        source_systems: list[str] | None = None,
        metadata_filters: Mapping[str, Any] | None = None,
    ) -> RetrievalResult:
        cfg = self.settings.retrieval
        tracer = self.services.tracer
        timings: dict[str, float] = {}
        async with tracer.span("retrieval", question=question, user_id=user.id) as span:
            t0 = perf_counter()

            async with tracer.span("rewrite") as sp:
                t = perf_counter()
                prepared = await self.queries.prepare(question, history)
                timings["rewrite"] = _ms(t)
                sp.set(
                    rewritten=prepared.standalone,
                    multi_queries=prepared.extra_queries,
                    hyde=prepared.hyde_text is not None,
                    ms=timings["rewrite"],
                )

            filters = SearchFilters(
                principals=user.principals(),
                statuses=self.statuses,
                source_systems=source_systems or None,
                metadata={**prepared.inferred_filters, **(metadata_filters or {})},
                valid_at=self.today(),
            )

            dense_lists, lexical_lists = await self._search_indexes(prepared, filters, timings)

            async with tracer.span("fusion") as sp:
                t = perf_counter()
                candidates = await self._fuse(dense_lists, lexical_lists)
                timings["fusion"] = _ms(t)
                sp.set(
                    candidates=len(candidates),
                    scores=[round(c.fused_score or 0.0, 5) for c in candidates[:10]],
                    ms=timings["fusion"],
                )

            async with tracer.span("rerank") as sp:
                t = perf_counter()
                top = await self._rerank(prepared.standalone, candidates)
                timings["rerank"] = _ms(t)
                sp.set(
                    reranker=self.services.reranker.registry_name
                    or type(self.services.reranker).__name__,
                    scores=[c.rerank_score for c in top],
                    ms=timings["rerank"],
                )

            if cfg.parent_document and top:
                top = await self._expand_parents(top)
            top = await self._fill_document_info(top)
            for guardrail in self.services.guardrails:
                top = await guardrail.check_context(top)

            scores = [c.rerank_score for c in top if c.rerank_score is not None]
            best = max(scores) if scores else None
            below = bool(
                cfg.min_rerank_score is not None
                and best is not None
                and best < cfg.min_rerank_score
            )
            timings["total"] = _ms(t0)
            span.set(
                rewritten_question=prepared.standalone,
                n_candidates=len(candidates),
                n_top=len(top),
                best_rerank_score=best,
                below_threshold=below,
                timings=timings,
            )
            return RetrievalResult(
                rewritten_question=prepared.standalone,
                candidates=candidates,
                top=top,
                below_threshold=below,
                queries=[prepared.standalone, *prepared.extra_queries],
                best_score=best,
            )

    # ------------------------------------------------------------------ stages
    async def _search_indexes(
        self, prepared: PreparedQuery, filters: SearchFilters, timings: dict[str, float]
    ) -> tuple[list[list[ScoredChunk]], list[list[ScoredChunk]]]:
        cfg = self.settings.retrieval
        tracer = self.services.tracer
        embedder = self.services.embedder
        queries = [prepared.standalone, *prepared.extra_queries]

        async def dense_one(text: str, as_document: bool) -> list[ScoredChunk]:
            if as_document:  # HyDE: the hypothetical answer looks like a document
                embedding = (await embedder.embed_documents([text]))[0]
            else:
                embedding = await embedder.embed_query(text)
            return await self.services.vector_index.search(embedding, filters, cfg.dense_k)

        async def dense() -> list[list[ScoredChunk]]:
            async with tracer.span("dense", k=cfg.dense_k) as sp:
                t = perf_counter()
                inputs = [(q, False) for q in queries]
                if prepared.hyde_text:
                    inputs.append((prepared.hyde_text, True))
                lists = await _gather_ok([dense_one(q, doc) for q, doc in inputs], "dense")
                timings["dense"] = _ms(t)
                sp.set(hits=[len(x) for x in lists], ms=timings["dense"])
                return lists

        async def lexical() -> list[list[ScoredChunk]]:
            async with tracer.span("lexical", k=cfg.lexical_k) as sp:
                t = perf_counter()
                lists = await _gather_ok(
                    [
                        self.services.lexical_index.search(q, filters, cfg.lexical_k)
                        for q in queries
                    ],
                    "lexical",
                )
                timings["lexical"] = _ms(t)
                sp.set(hits=[len(x) for x in lists], ms=timings["lexical"])
                return lists

        results = await asyncio.gather(dense(), lexical(), return_exceptions=True)
        dense_lists: list[list[ScoredChunk]] = []
        lexical_lists: list[list[ScoredChunk]] = []
        errors = [r for r in results if isinstance(r, BaseException)]
        if len(errors) == 2:
            raise RetrievalError(f"dense and lexical searches failed: {errors[0]}") from errors[0]
        if not isinstance(results[0], BaseException):
            dense_lists = results[0]
        if not isinstance(results[1], BaseException):
            lexical_lists = results[1]
        return dense_lists, lexical_lists

    async def _fuse(
        self, dense_lists: list[list[ScoredChunk]], lexical_lists: list[list[ScoredChunk]]
    ) -> list[RetrievedChunk]:
        cfg = self.settings.retrieval
        all_lists = [*dense_lists, *lexical_lists]
        n_dense = len(dense_lists)

        # question/summary hits vote for their parent chunk
        direct_hits: dict[UUID, ScoredChunk] = {}
        via_hits: dict[UUID, ScoredChunk] = {}
        id_lists: list[list[UUID]] = []
        for hit_list in all_lists:
            ids = []
            for hit in hit_list:
                cid = _canonical_id(hit)
                ids.append(cid)
                (direct_hits if cid == hit.chunk_id else via_hits).setdefault(cid, hit)
            id_lists.append(ids)

        fused = rrf_detailed(id_lists, k=cfg.rrf_k)[: cfg.candidates]

        parents: dict[UUID, Chunk] = {}
        missing = [it.id for it in fused if it.id not in direct_hits]
        if missing:
            try:
                parents = {c.id: c for c in await self.services.metadata.get_chunks(missing)}
            except Exception as exc:
                log.warning("Cannot resolve parent chunks: %s", exc)

        out: list[RetrievedChunk] = []
        seen_content: set[str] = set()
        for item in fused:
            hit = direct_hits.get(item.id) or via_hits[item.id]
            base = self._to_retrieved(item.id, hit, parents.get(item.id))
            if base is None:
                continue
            key = re.sub(r"\s+", " ", base.content).strip().casefold()
            if key in seen_content:
                continue
            seen_content.add(key)
            dense_ranks = [r for i, r in item.ranks.items() if i < n_dense]
            lexical_ranks = [r for i, r in item.ranks.items() if i >= n_dense]
            out.append(
                base.model_copy(
                    update={
                        "dense_rank": min(dense_ranks) if dense_ranks else None,
                        "lexical_rank": min(lexical_ranks) if lexical_ranks else None,
                        "fused_score": item.score,
                        "score": item.score,
                    }
                )
            )
        return out

    @staticmethod
    def _to_retrieved(cid: UUID, hit: ScoredChunk, parent: Chunk | None) -> RetrievedChunk | None:
        if cid == hit.chunk_id:
            return RetrievedChunk(**hit.model_dump())
        if parent is None:  # parent vanished (deleted/reindexed): the hit is stale
            return None
        # keep the hit's document info (title/url/version) but expose the parent's text
        return RetrievedChunk(
            chunk_id=parent.id,
            document_id=parent.document_id,
            score=hit.score,
            content=parent.content,
            section_path=parent.section_path,
            page=parent.page,
            kind="chunk",
            parent_id=None,
            title=hit.title,
            url=hit.url,
            version=hit.version,
            source_system=hit.source_system,
            metadata=parent.metadata,
        )

    async def _rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        top_k = self.settings.retrieval.top_k
        if not candidates:
            return []
        try:
            ranked = await asyncio.wait_for(
                self.services.reranker.rerank(query, candidates, top_k), RERANK_TIMEOUT
            )
        except Exception as exc:  # degrade to fused order rather than failing the request
            log.warning(
                "Reranker failed (%s): %s: fused order kept",
                type(self.services.reranker).__name__,
                exc,
            )
            return [c.model_copy(update={"rerank_score": None}) for c in candidates[:top_k]]
        return [
            c.model_copy(update={"score": c.rerank_score}) if c.rerank_score is not None else c
            for c in ranked[:top_k]
        ]

    async def _expand_parents(self, top: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Replace each chunk's text with its section neighbours (applied after rerank, top_k only)."""
        doc_ids = list(dict.fromkeys(c.document_id for c in top))
        try:
            fetched = await asyncio.gather(
                *(self.services.metadata.get_document_chunks(d) for d in doc_ids)
            )
        except Exception as exc:
            log.warning("Parent-document expansion failed: %s", exc)
            return top
        by_doc = {
            d: sorted((c for c in chunks if c.kind == "chunk"), key=lambda c: c.chunk_index)
            for d, chunks in zip(doc_ids, fetched, strict=True)
        }
        out: list[RetrievedChunk] = []
        covered: set[UUID] = set()
        for chunk in top:
            if chunk.chunk_id in covered:  # already merged into a better-ranked chunk
                continue
            siblings = by_doc.get(chunk.document_id, [])
            pos = next((i for i, c in enumerate(siblings) if c.id == chunk.chunk_id), None)
            if pos is None:
                out.append(chunk)
                continue
            if chunk.section_path:
                group = [c for c in siblings if c.section_path == chunk.section_path]
            else:
                group = siblings[max(0, pos - 1) : pos + 2]
            group = self._window(group, chunk.chunk_id, budget=1500)
            covered.update(c.id for c in group)
            out.append(chunk.model_copy(update={"content": "\n\n".join(c.content for c in group)}))
        return out

    @staticmethod
    def _window(group: list[Chunk], center: UUID, budget: int) -> list[Chunk]:
        idx = next(i for i, c in enumerate(group) if c.id == center)
        lo = hi = idx
        used = count_tokens(group[idx].content)
        while True:
            grew = False
            for j, side in ((lo - 1, "lo"), (hi + 1, "hi")):
                if 0 <= j < len(group) and used + count_tokens(group[j].content) <= budget:
                    used += count_tokens(group[j].content)
                    lo, hi = (j, hi) if side == "lo" else (lo, j)
                    grew = True
            if not grew:
                break
        return group[lo : hi + 1]

    async def _fill_document_info(self, top: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Fill document_date (and missing title/url/version) from the metadata store."""
        doc_ids = list(dict.fromkeys(c.document_id for c in top))
        if not doc_ids:
            return top
        results = await asyncio.gather(
            *(self.services.metadata.get_document(d) for d in doc_ids), return_exceptions=True
        )
        docs = {
            d: r
            for d, r in zip(doc_ids, results, strict=True)
            if r is not None and not isinstance(r, BaseException)
        }
        out = []
        for c in top:
            doc = docs.get(c.document_id)
            if doc is None:
                out.append(c)
                continue
            stamp = doc.source_updated_at or doc.updated_at
            out.append(
                c.model_copy(
                    update={
                        "document_date": c.document_date or doc.valid_from or stamp.date(),
                        "title": c.title or doc.title,
                        "url": c.url or doc.url,
                        "version": c.version or doc.version,
                    }
                )
            )
        return out


def _ms(start: float) -> float:
    return round((perf_counter() - start) * 1000, 2)
