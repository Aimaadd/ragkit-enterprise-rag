"""In-memory fakes of the core interfaces, for ingestion tests (no network, no docker).

``make_services()`` assembles a ``Services`` with these fakes plus the real parser/chunker.
"""

from __future__ import annotations

import abc
import asyncio
import hashlib
import io
import math
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from ragkit.app.container import Services
from ragkit.core.config import ConnectorConfig, Settings
from ragkit.core.interfaces import (
    LLM,
    Connector,
    Embedder,
    LexicalIndex,
    MessageQueue,
    MetadataStore,
    ObjectStore,
    Reranker,
    VectorIndex,
)
from ragkit.core.models import (
    AuditEvent,
    ChatMessage,
    Chunk,
    ConnectorEvent,
    ConversationRecord,
    DocumentRecord,
    DocumentStatus,
    Feedback,
    IndexedChunk,
    IngestionFailure,
    LLMDelta,
    LLMResult,
    MessageRecord,
    QueueMessage,
    ScoredChunk,
    SearchFilters,
)
from ragkit.core.observability import NoopTracer


class FakeMetadataStore(MetadataStore):
    def __init__(self) -> None:
        self.docs: dict[UUID, DocumentRecord] = {}
        self.order: dict[UUID, int] = {}
        self.chunks: dict[UUID, list[Chunk]] = {}
        self.cursors: dict[str, str | None] = {}
        self.failures: list[IngestionFailure] = []
        self.status_calls: list[tuple[UUID, DocumentStatus]] = []

    async def migrate(self) -> None: ...

    async def upsert_document(self, record: DocumentRecord) -> DocumentRecord:
        self.order.setdefault(record.id, len(self.order))
        self.docs[record.id] = record.model_copy(deep=True)
        return record

    async def get_document(self, document_id: UUID) -> DocumentRecord | None:
        d = self.docs.get(document_id)
        return d.model_copy(deep=True) if d else None

    async def get_document_by_source(
        self, source_system: str, source_id: str, version: str | None = None
    ) -> DocumentRecord | None:
        matches = [
            d for d in self.docs.values()
            if d.source_system == source_system and d.source_id == source_id
            and d.status is not DocumentStatus.DELETED
            and (version is None or d.version == version)
        ]
        if not matches:
            return None
        return max(matches, key=lambda d: self.order[d.id]).model_copy(deep=True)

    async def list_documents(
        self, connector: str | None = None, source_system: str | None = None,
        status: DocumentStatus | None = None, limit: int = 100, offset: int = 0,
    ) -> list[DocumentRecord]:
        docs = [
            d for d in sorted(self.docs.values(), key=lambda d: self.order[d.id])
            if (connector is None or d.connector == connector)
            and (source_system is None or d.source_system == source_system)
            and (status is None or d.status == status)
        ]
        return [d.model_copy(deep=True) for d in docs[offset : offset + limit]]

    async def list_source_ids(self, connector: str) -> dict[str, list[UUID]]:
        out: dict[str, list[UUID]] = defaultdict(list)
        for d in self.docs.values():
            if d.connector == connector:
                out[d.source_id].append(d.id)
        return dict(out)

    async def set_document_status(self, document_id: UUID, status: DocumentStatus) -> None:
        self.status_calls.append((document_id, status))
        self.docs[document_id].status = status

    async def set_acl(self, document_id: UUID, principals: list[str]) -> None:
        self.docs[document_id].acl = list(principals)

    async def delete_document(self, document_id: UUID) -> None:
        self.docs.pop(document_id, None)
        self.chunks.pop(document_id, None)

    async def can_access(self, document_id: UUID, principals: list[str]) -> bool:
        d = self.docs.get(document_id)
        return bool(d and set(d.acl) & set(principals))

    async def replace_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None:
        if document_id not in self.docs:
            raise RuntimeError("replace_chunks before upsert_document")
        self.chunks[document_id] = [c.model_copy(deep=True) for c in chunks]

    async def get_chunks(self, chunk_ids: Sequence[UUID]) -> list[Chunk]:
        wanted = set(chunk_ids)
        return [c for cs in self.chunks.values() for c in cs if c.id in wanted]

    async def get_document_chunks(self, document_id: UUID) -> list[Chunk]:
        return list(self.chunks.get(document_id, []))

    async def get_cursor(self, connector: str) -> str | None:
        return self.cursors.get(connector)

    async def set_cursor(self, connector: str, cursor: str | None) -> None:
        self.cursors[connector] = cursor

    async def record_failure(self, failure: IngestionFailure) -> None:
        self.failures.append(failure)

    async def list_failures(self, connector: str | None = None, limit: int = 100) -> list[IngestionFailure]:
        return [f for f in self.failures if connector in (None, f.connector)][:limit]

    async def create_conversation(self, user_id: str, title: str | None = None) -> ConversationRecord:
        return ConversationRecord(user_id=user_id, title=title)

    async def get_conversation(self, conversation_id: UUID) -> ConversationRecord | None:
        return None

    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]:
        return []

    async def add_message(self, message: MessageRecord) -> MessageRecord:
        return message

    async def get_message(self, message_id: UUID) -> MessageRecord | None:
        return None

    async def get_messages(self, conversation_id: UUID) -> list[MessageRecord]:
        return []

    async def set_feedback(self, user_id: str, feedback: Feedback) -> None: ...

    async def delete_conversation(self, conversation_id: UUID, user_id: str) -> bool:
        return False

    async def delete_user_data(self, user_id: str) -> int:
        return 0

    async def purge_conversations(self, older_than: datetime) -> int:
        return 0

    async def audit(self, event: AuditEvent) -> None: ...


async def _unused(self: Any, *args: Any, **kwargs: Any) -> Any:
    return None


# conversation/audit methods are irrelevant to ingestion (and may grow): stub whatever is left
for _name in FakeMetadataStore.__abstractmethods__:
    setattr(FakeMetadataStore, _name, _unused)
abc.update_abstractmethods(FakeMetadataStore)  # type: ignore[type-abstract]


class FakeObjectStore(ObjectStore):
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes, content_type: str | None = None) -> str:
        self.data[key] = data
        return key

    async def get(self, key: str) -> bytes:
        return self.data[key]

    async def delete(self, key: str) -> None:
        self.data.pop(key, None)

    async def exists(self, key: str) -> bool:
        return key in self.data


class FakeQueue(MessageQueue):
    """Per-topic FIFO. ``published`` keeps every payload; ``acked``/``nacked`` record outcomes."""

    def __init__(self) -> None:
        self.queues: dict[str, asyncio.Queue[QueueMessage]] = defaultdict(asyncio.Queue)
        self.published: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.acked: list[QueueMessage] = []
        self.nacked: list[tuple[QueueMessage, bool]] = []

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        self.published[topic].append(payload)
        await self.queues[topic].put(QueueMessage(id=uuid4().hex, topic=topic, payload=payload))

    async def consume(self, topic: str, group: str = "ragkit") -> AsyncIterator[QueueMessage]:  # type: ignore[override]
        while True:
            yield await self.queues[topic].get()

    async def ack(self, message: QueueMessage) -> None:
        self.acked.append(message)

    async def nack(self, message: QueueMessage, requeue: bool = True) -> None:
        self.nacked.append((message, requeue))
        if requeue:
            await self.queues[message.topic].put(message.model_copy(update={"attempts": message.attempts + 1}))


class FakeEmbedder(Embedder):
    """Deterministic bag-of-words hash embedder (cosine-friendly)."""

    def __init__(self, dimension: int = 32, model_name: str = "fake-embed-v1") -> None:
        self.dimension = dimension
        self.model_name = model_name
        self.calls: list[list[str]] = []
        self.fail_times = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dimension
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dimension] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("embedder unavailable")
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @property
    def texts_embedded(self) -> int:
        return sum(len(c) for c in self.calls)


class _FakeIndex:
    def __init__(self) -> None:
        self.rows: dict[UUID, IndexedChunk] = {}
        self.access_calls: list[tuple[UUID, list[str], DocumentStatus]] = []
        self.deleted: list[UUID] = []

    async def ensure_schema(self, *args: Any) -> None: ...

    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        for c in chunks:
            self.rows[c.id] = c

    async def delete_document(self, document_id: UUID) -> None:
        self.deleted.append(document_id)
        for cid in [i for i, c in self.rows.items() if c.document_id == document_id]:
            del self.rows[cid]

    async def update_document_access(self, document_id: UUID, acl: list[str], status: DocumentStatus) -> None:
        self.access_calls.append((document_id, list(acl), status))
        for c in self.rows.values():
            if c.document_id == document_id:
                c.acl, c.status = list(acl), status

    def for_document(self, document_id: UUID) -> list[IndexedChunk]:
        return [c for c in self.rows.values() if c.document_id == document_id]

    def _allowed(self, c: IndexedChunk, f: SearchFilters) -> bool:
        return bool(set(c.acl) & set(f.principals)) and c.status in f.statuses

    @staticmethod
    def _scored(c: IndexedChunk, score: float) -> ScoredChunk:
        return ScoredChunk(
            chunk_id=c.id, document_id=c.document_id, score=score, content=c.content,
            section_path=c.section_path, page=c.page, kind=c.kind, parent_id=c.parent_id, title=c.title,
        )


class FakeVectorIndex(_FakeIndex, VectorIndex):
    async def search(self, embedding: Sequence[float], filters: SearchFilters, k: int) -> list[ScoredChunk]:
        scored = [
            self._scored(c, sum(a * b for a, b in zip(embedding, c.embedding or [], strict=False)))
            for c in self.rows.values() if self._allowed(c, filters)
        ]
        return sorted(scored, key=lambda s: -s.score)[:k]


class FakeLexicalIndex(_FakeIndex, LexicalIndex):
    async def ensure_schema(self, *args: Any) -> None: ...

    async def search(self, query: str, filters: SearchFilters, k: int) -> list[ScoredChunk]:
        terms = set(query.lower().split())
        scored = [
            self._scored(c, float(len(terms & set(c.content.lower().split()))))
            for c in self.rows.values() if self._allowed(c, filters)
        ]
        return sorted((s for s in scored if s.score > 0), key=lambda s: -s.score)[:k]


class FakeReranker(Reranker):
    async def rerank(self, query: str, candidates: Sequence[Any], top_k: int) -> list[Any]:
        return list(candidates)[:top_k]


class FakeLLM(LLM):
    """``handler(prompt) -> text`` (sync or async). Records every prompt in ``prompts``."""

    def __init__(
        self,
        handler: Callable[[str], str | Awaitable[str]] | None = None,
        model_name: str = "fake-llm",
    ) -> None:
        self.model_name = model_name
        self.handler = handler or (lambda prompt: "")
        self.prompts: list[str] = []
        self.json_modes: list[bool] = []

    async def complete(
        self, messages: Sequence[ChatMessage], *, temperature: float | None = None,
        max_tokens: int | None = None, model: str | None = None, json_mode: bool = False,
    ) -> LLMResult:
        prompt = messages[-1].content
        self.prompts.append(prompt)
        self.json_modes.append(json_mode)
        out = self.handler(prompt)
        if asyncio.iscoroutine(out):
            out = await out
        return LLMResult(text=str(out), model=self.model_name)

    async def stream(self, messages: Sequence[ChatMessage], **kwargs: Any) -> AsyncIterator[LLMDelta]:  # type: ignore[override]
        yield LLMDelta(text=(await self.complete(messages)).text, finish_reason="stop")


class FakeConnector(Connector):
    """Yields the events it was given. ``events`` may be replaced between syncs."""

    source_system = "fake"

    def __init__(
        self, config: ConnectorConfig, events: list[ConnectorEvent] | None = None,
        emits_deletes: bool = False, cursor: str | None = "cursor-1",
    ) -> None:
        super().__init__(config)
        self.events: list[ConnectorEvent] = events or []
        self.emits_deletes = emits_deletes  # type: ignore[misc]
        self.cursor = cursor
        self.received_cursors: list[str | None] = []
        self.error: Exception | None = None

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:  # type: ignore[override]
        self.received_cursors.append(cursor)
        for e in list(self.events):
            yield e
        if self.error:
            raise self.error
        self._next_cursor = self.cursor


def make_services(
    settings: Settings | None = None,
    *,
    connectors: list[FakeConnector] | None = None,
    llm: LLM | None = None,
    chunker: Any = None,
    parser: Any = None,
) -> Services:
    """A ``Services`` made of fakes (+ the real auto parser and structured chunker)."""
    from ragkit.ingestion.chunkers.structured import StructuredChunker
    from ragkit.ingestion.parsers.auto import AutoParser

    settings = settings or Settings()
    llm = llm or FakeLLM()
    return Services(
        settings=settings,
        metadata=FakeMetadataStore(),  # type: ignore[abstract]
        objects=FakeObjectStore(),
        queue=FakeQueue(),
        parser=parser or AutoParser(),
        chunker=chunker or StructuredChunker(),
        embedder=FakeEmbedder(),
        vector_index=FakeVectorIndex(),
        lexical_index=FakeLexicalIndex(),
        reranker=FakeReranker(),
        llm=llm,
        rewrite_llm=llm,
        guardrails=[],
        tracer=NoopTracer(),
        connectors={c.name: c for c in connectors or []},
    )


def make_pdf(pages: Sequence[Sequence[str]]) -> bytes:
    """Minimal text PDF (Helvetica, WinAnsi): one list of lines per page."""
    objs: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: (
            f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] "
            f"/Count {len(pages)} >>"
        ).encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    }
    for i, lines in enumerate(pages):
        ops = ["BT", "/F1 12 Tf"]
        for row, line in enumerate(lines):
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops += [f"1 0 0 1 72 {760 - 16 * row} Tm", f"({esc}) Tj"]
        ops.append("ET")
        stream = "\n".join(ops).encode("cp1252")
        objs[4 + 2 * i] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        ).encode()
        objs[5 + 2 * i] = b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream"
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for num in sorted(objs):
        offsets[num] = out.tell()
        out.write(f"{num} 0 obj\n".encode() + objs[num] + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for num in sorted(objs):
        out.write(f"{offsets[num]:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out.getvalue()
