"""In-memory fakes of the core interfaces for unit tests of retrieval/generation.

They honour ``SearchFilters`` (ACL, status, validity...) the way a real index must and record
every call, so tests can assert that ACL filters are applied inside the search.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

from ragkit.app.container import Services
from ragkit.core.config import Settings
from ragkit.core.interfaces import (
    LLM,
    Embedder,
    Guardrail,
    LexicalIndex,
    MetadataStore,
    Reranker,
    Span,
    Tracer,
    VectorIndex,
)
from ragkit.core.models import (
    AuditEvent,
    ChatMessage,
    Chunk,
    ConversationRecord,
    DocumentRecord,
    DocumentStatus,
    Feedback,
    IndexedChunk,
    LLMDelta,
    LLMResult,
    MessageRecord,
    RetrievedChunk,
    ScoredChunk,
    SearchFilters,
)
from ragkit.generation._text import significant_stems
from ragkit.retrieval.rerankers.none import NoReranker


def matches(chunk: IndexedChunk, f: SearchFilters) -> bool:
    if not set(chunk.acl) & set(f.principals):
        return False
    if chunk.status not in f.statuses:
        return False
    if f.source_systems and chunk.source_system not in f.source_systems:
        return False
    if f.document_ids and chunk.document_id not in f.document_ids:
        return False
    if f.languages and chunk.language not in f.languages:
        return False
    if f.kinds and chunk.kind not in f.kinds:
        return False
    if f.valid_at:
        if chunk.valid_from and chunk.valid_from > f.valid_at:
            return False
        if chunk.valid_to and chunk.valid_to < f.valid_at:
            return False
    merged = {**chunk.doc_metadata, **chunk.metadata}
    return all(merged.get(k) == v for k, v in f.metadata.items())


def _scored(chunk: IndexedChunk, score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        score=score,
        content=chunk.content,
        section_path=chunk.section_path,
        page=chunk.page,
        kind=chunk.kind,
        parent_id=chunk.parent_id,
        title=chunk.title,
        url=chunk.url,
        version=chunk.version,
        source_system=chunk.source_system,
        metadata=chunk.metadata,
    )


class FakeEmbedder(Embedder):
    model_name = "fake-embedder"
    dimension = 64

    async def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for stem in significant_stems(text):
            vec[int(hashlib.md5(stem.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [await self._embed(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return await self._embed(text)


class FakeVectorIndex(VectorIndex):
    def __init__(self) -> None:
        self.chunks: dict[UUID, IndexedChunk] = {}
        self.calls: list[SearchFilters] = []

    async def ensure_schema(self, dimension: int, model_name: str) -> None:
        return None

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        self.chunks.update({c.id: c for c in chunks})

    async def delete_document(self, document_id: UUID) -> None:
        self.chunks = {k: c for k, c in self.chunks.items() if c.document_id != document_id}

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        for c in self.chunks.values():
            if c.document_id == document_id:
                c.acl, c.status = acl, status

    async def search(
        self, embedding: Sequence[float], filters: SearchFilters, k: int
    ) -> list[ScoredChunk]:
        self.calls.append(filters)
        scored = [
            (sum(a * b for a, b in zip(embedding, c.embedding or [], strict=False)), c)
            for c in self.chunks.values()
            if matches(c, filters)
        ]
        scored = [(s, c) for s, c in scored if s > 0]
        scored.sort(key=lambda x: -x[0])
        return [_scored(c, s) for s, c in scored[:k]]


class FakeLexicalIndex(LexicalIndex):
    def __init__(self) -> None:
        self.chunks: dict[UUID, IndexedChunk] = {}
        self.calls: list[tuple[str, SearchFilters]] = []

    async def ensure_schema(self) -> None:
        return None

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        self.chunks.update({c.id: c for c in chunks})

    async def delete_document(self, document_id: UUID) -> None:
        self.chunks = {k: c for k, c in self.chunks.items() if c.document_id != document_id}

    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None:
        for c in self.chunks.values():
            if c.document_id == document_id:
                c.acl, c.status = acl, status

    async def search(self, query: str, filters: SearchFilters, k: int) -> list[ScoredChunk]:
        self.calls.append((query, filters))
        q = significant_stems(query)
        scored = [
            (float(len(q & significant_stems(c.text_for_embedding()))), c)
            for c in self.chunks.values()
            if matches(c, filters)
        ]
        scored = [(s, c) for s, c in scored if s > 0]
        scored.sort(key=lambda x: -x[0])
        return [_scored(c, s) for s, c in scored[:k]]


class FakeMetadataStore(MetadataStore):
    def __init__(self) -> None:
        self.documents: dict[UUID, DocumentRecord] = {}
        self.chunks: dict[UUID, Chunk] = {}
        self.conversations: dict[UUID, ConversationRecord] = {}
        self.messages: dict[UUID, list[MessageRecord]] = {}
        self.audit_events: list[AuditEvent] = []

    async def migrate(self) -> None:
        return None

    async def upsert_document(self, record: DocumentRecord) -> DocumentRecord:
        self.documents[record.id] = record
        return record

    async def get_document(self, document_id: UUID) -> DocumentRecord | None:
        return self.documents.get(document_id)

    async def get_document_by_source(
        self, source_system: str, source_id: str, version: str | None = None
    ):
        return None

    async def list_documents(
        self, connector=None, source_system=None, status=None, limit=100, offset=0
    ):
        return list(self.documents.values())

    async def list_source_ids(self, connector: str) -> dict[str, list[UUID]]:
        return {}

    async def set_document_status(self, document_id: UUID, status: DocumentStatus) -> None:
        self.documents[document_id].status = status

    async def set_acl(self, document_id: UUID, principals: list[str]) -> None:
        self.documents[document_id].acl = principals

    async def delete_document(self, document_id: UUID) -> None:
        self.documents.pop(document_id, None)

    async def can_access(self, document_id: UUID, principals: list[str]) -> bool:
        doc = self.documents.get(document_id)
        return bool(doc and set(doc.acl) & set(principals))

    async def replace_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        self.chunks = {k: c for k, c in self.chunks.items() if c.document_id != document_id}
        self.chunks.update({c.id: c for c in chunks})

    async def get_chunks(self, chunk_ids: Sequence[UUID]) -> list[Chunk]:
        return [self.chunks[i] for i in chunk_ids if i in self.chunks]

    async def get_document_chunks(self, document_id: UUID) -> list[Chunk]:
        return sorted(
            (c for c in self.chunks.values() if c.document_id == document_id),
            key=lambda c: c.chunk_index,
        )

    async def get_cursor(self, connector: str) -> str | None:
        return None

    async def set_cursor(self, connector: str, cursor: str | None) -> None:
        return None

    async def record_failure(self, failure) -> None:
        return None

    async def list_failures(self, connector=None, limit=100):
        return []

    async def create_conversation(
        self, user_id: str, title: str | None = None
    ) -> ConversationRecord:
        conv = ConversationRecord(user_id=user_id, title=title)
        self.conversations[conv.id] = conv
        self.messages[conv.id] = []
        return conv

    async def get_conversation(self, conversation_id: UUID) -> ConversationRecord | None:
        return self.conversations.get(conversation_id)

    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]:
        return [c for c in self.conversations.values() if c.user_id == user_id][:limit]

    async def add_message(self, message: MessageRecord) -> MessageRecord:
        self.messages.setdefault(message.conversation_id, []).append(message)
        return message

    async def get_message(self, message_id: UUID) -> MessageRecord | None:
        return next((m for ms in self.messages.values() for m in ms if m.id == message_id), None)

    async def get_messages(self, conversation_id: UUID) -> list[MessageRecord]:
        return list(self.messages.get(conversation_id, []))

    async def set_feedback(self, user_id: str, feedback: Feedback) -> None:
        return None

    async def delete_conversation(self, conversation_id: UUID, user_id: str) -> bool:
        conv = self.conversations.get(conversation_id)
        if conv is None or conv.user_id != user_id:
            return False
        del self.conversations[conversation_id]
        self.messages.pop(conversation_id, None)
        return True

    async def delete_user_data(self, user_id: str) -> int:
        return 0

    async def purge_conversations(self, older_than: datetime) -> int:
        return 0

    async def audit(self, event: AuditEvent) -> None:
        self.audit_events.append(event)


class FakeLLM(LLM):
    """Scripted LLM. ``responses``: list consumed in order (last one repeats) or a callable
    ``messages -> str``. Set ``error`` to make every call raise it."""

    def __init__(
        self,
        responses: Sequence[str] | Callable[[Sequence[ChatMessage]], str] = ("Réponse. [1]",),
        model_name: str = "fake-llm",
        error: Exception | None = None,
    ):
        self.responses = responses
        self.model_name = model_name
        self.error = error
        self.calls: list[list[ChatMessage]] = []

    def _next(self, messages: Sequence[ChatMessage]) -> str:
        self.calls.append(list(messages))
        if self.error is not None:
            raise self.error
        if callable(self.responses):
            return self.responses(messages)
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]

    async def complete(
        self, messages, *, temperature=None, max_tokens=None, model=None, json_mode=False
    ):
        text = self._next(messages)
        return LLMResult(
            text=text, model=self.model_name, tokens_in=10, tokens_out=len(text.split())
        )

    async def stream(
        self, messages, *, temperature=None, max_tokens=None, model=None
    ) -> AsyncIterator[LLMDelta]:
        text = self._next(messages)
        for piece in re.findall(r"\S+\s*", text):
            yield LLMDelta(text=piece)
        yield LLMDelta(finish_reason="stop", tokens_in=10, tokens_out=len(text.split()))


class _FakeSpan(Span):
    def __init__(self, record: dict[str, Any]):
        self.record = record

    def set(self, **attributes: Any) -> None:
        self.record["attributes"].update(attributes)

    def event(self, name: str, **attributes: Any) -> None:
        self.record.setdefault("events", []).append((name, attributes))


class RecordingTracer(Tracer):
    """Records spans as ``{"name", "path", "attributes"}`` dicts in start order."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self._stack: ContextVar[tuple[str, ...]] = ContextVar("recording_tracer_stack", default=())

    @asynccontextmanager
    async def span(self, name: str, **attributes: Any) -> AsyncIterator[Span]:
        stack = self._stack.get()
        record = {"name": name, "path": "/".join([*stack, name]), "attributes": dict(attributes)}
        self.spans.append(record)
        token = self._stack.set((*stack, name))
        try:
            yield _FakeSpan(record)
        finally:
            self._stack.reset(token)

    @property
    def paths(self) -> list[str]:
        return [s["path"] for s in self.spans]


def make_services(
    settings: Settings | None = None,
    *,
    llm: LLM | None = None,
    rewrite_llm: LLM | None = None,
    reranker: Reranker | None = None,
    guardrails: Sequence[Guardrail] = (),
) -> Services:
    llm = llm or FakeLLM()
    return Services(
        settings=settings or Settings(),
        metadata=FakeMetadataStore(),
        objects=None,  # type: ignore[arg-type]
        queue=None,  # type: ignore[arg-type]
        parser=None,  # type: ignore[arg-type]
        chunker=None,  # type: ignore[arg-type]
        embedder=FakeEmbedder(),
        vector_index=FakeVectorIndex(),
        lexical_index=FakeLexicalIndex(),
        reranker=reranker or NoReranker(),
        llm=llm,
        rewrite_llm=rewrite_llm or llm,
        guardrails=list(guardrails),
        tracer=RecordingTracer(),
    )


async def add_document(
    services: Services,
    title: str,
    texts: Sequence[str],
    *,
    acl: Sequence[str] = ("public",),
    status: DocumentStatus = DocumentStatus.ACTIVE,
    version: str | None = "1",
    url: str | None = None,
    source_system: str = "fs",
    section_path: str | None = None,
    questions: dict[int, Sequence[str]] | None = None,
    valid_from: date | None = None,
    valid_to: date | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[DocumentRecord, list[Chunk]]:
    """Store a document and its chunks in metadata, vector and lexical fakes.

    ``questions`` maps a chunk position to hypothetical questions indexed as ``kind='question'``
    entries pointing to that chunk (the question text is NOT stored in the metadata store).
    """
    doc = DocumentRecord(
        source_system=source_system,
        source_id=title,
        title=title,
        url=url,
        version=version,
        status=status,
        valid_from=valid_from,
        valid_to=valid_to,
        content_hash="h",
        raw_object_key="k",
        acl=list(acl),
        metadata=metadata or {},
        updated_at=datetime(2024, 5, 1, tzinfo=UTC),
    )
    await services.metadata.upsert_document(doc)
    chunks = [
        Chunk(document_id=doc.id, chunk_index=i, content=t, section_path=section_path)
        for i, t in enumerate(texts)
    ]
    await services.metadata.replace_chunks(doc.id, chunks)
    entries = [(c, c.content, None) for c in chunks]
    for pos, qs in (questions or {}).items():
        parent = chunks[pos]
        entries += [
            (
                Chunk(
                    document_id=doc.id,
                    chunk_index=1000 + pos,
                    content=q,
                    kind="question",
                    parent_id=parent.id,
                ),
                q,
                parent.id,
            )
            for q in qs
        ]
    vectors = await services.embedder.embed_documents([e[1] for e in entries])
    indexed = [
        IndexedChunk(
            **c.model_dump(),
            embedding=vec,
            acl=list(acl),
            status=status,
            source_system=source_system,
            title=title,
            url=url,
            version=version,
            valid_from=valid_from,
            valid_to=valid_to,
            doc_metadata=metadata or {},
        )
        for (c, _, _), vec in zip(entries, vectors, strict=True)
    ]
    await services.vector_index.upsert(indexed)
    await services.lexical_index.upsert(indexed)
    return doc, chunks


__all__ = [
    "FakeEmbedder",
    "FakeLLM",
    "FakeLexicalIndex",
    "FakeMetadataStore",
    "FakeVectorIndex",
    "RecordingTracer",
    "RetrievedChunk",
    "add_document",
    "make_services",
    "matches",
]
