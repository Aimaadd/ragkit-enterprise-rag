"""Abstract interfaces for every pluggable brick.

Each brick is replaceable without touching the rest (principle 6 of the guide).
Implementations live in the package of their kind (see ``ragkit.core.registry``)
and register themselves with ``@register(kind, name)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any, ClassVar, Self
from uuid import UUID

from ragkit.core.config import ConnectorConfig
from ragkit.core.models import (
    AuditEvent,
    ChatMessage,
    Chunk,
    ConnectorEvent,
    ConversationRecord,
    DocumentRecord,
    DocumentStatus,
    Feedback,
    GuardrailResult,
    IndexedChunk,
    IngestionFailure,
    LLMDelta,
    LLMResult,
    MessageRecord,
    ParsedDocument,
    QueueMessage,
    RetrievedChunk,
    ScoredChunk,
    SearchFilters,
    User,
)


class Component:
    """Base for every pluggable component."""

    registry_name: ClassVar[str] = ""

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> Self:
        return cls(**options)

    async def startup(self) -> None:  # open pools, load models...
        return None

    async def aclose(self) -> None:
        return None

    async def healthcheck(self) -> bool:
        return True


# --------------------------------------------------------------------------- sources


class Connector(Component, ABC):
    """Reads a source system and yields change events.

    Contract:
      * ``sync(cursor)`` yields events. ``cursor is None`` means full sync.
      * After the iteration completes, ``next_cursor()`` returns the cursor to persist.
      * If ``emits_deletes`` is False, the connector must list every existing document on
        each sync (yielding SEEN for unchanged ones); the pipeline then deletes documents
        that were not seen.
      * Documents' ``acl`` must be filled with source permissions mapped to principals
        (groups/emails); leave empty to fall back to ``config.default_acl``.
      * Never raise for a single bad item: log it and continue. Raise ConnectorError for
        fatal problems (auth, config).
    """

    source_system: ClassVar[str] = ""
    emits_deletes: ClassVar[bool] = False

    def __init__(self, config: ConnectorConfig):
        self.config = config
        self.name = config.name
        self._next_cursor: str | None = None

    @classmethod
    def from_config(cls, config: ConnectorConfig) -> Self:
        return cls(config)

    @abstractmethod
    def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]: ...

    def next_cursor(self) -> str | None:
        return self._next_cursor


class ObjectStore(Component, ABC):
    @abstractmethod
    async def put(self, key: str, data: bytes, content_type: str | None = None) -> str: ...

    @abstractmethod
    async def get(self, key: str) -> bytes: ...

    @abstractmethod
    async def delete(self, key: str) -> None: ...

    @abstractmethod
    async def exists(self, key: str) -> bool: ...


class MessageQueue(Component, ABC):
    """At-least-once queue. Topics used: ``documents`` (ConnectorEvent json), ``dead-letter``."""

    @abstractmethod
    async def publish(self, topic: str, payload: dict[str, Any]) -> None: ...

    @abstractmethod
    def consume(self, topic: str, group: str = "ragkit") -> AsyncIterator[QueueMessage]: ...

    @abstractmethod
    async def ack(self, message: QueueMessage) -> None: ...

    @abstractmethod
    async def nack(self, message: QueueMessage, requeue: bool = True) -> None: ...


class MetadataStore(Component, ABC):
    """Documents, ACL, chunks (canonical text), sync cursors, conversations, audit."""

    @abstractmethod
    async def migrate(self) -> None: ...

    # documents
    @abstractmethod
    async def upsert_document(self, record: DocumentRecord) -> DocumentRecord: ...

    @abstractmethod
    async def get_document(self, document_id: UUID) -> DocumentRecord | None: ...

    @abstractmethod
    async def get_document_by_source(
        self, source_system: str, source_id: str, version: str | None = None
    ) -> DocumentRecord | None:
        """Latest (non-deleted) record for this source id, or the given version."""

    @abstractmethod
    async def list_documents(
        self,
        connector: str | None = None,
        source_system: str | None = None,
        status: DocumentStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentRecord]: ...

    @abstractmethod
    async def list_source_ids(self, connector: str) -> dict[str, list[UUID]]:
        """source_id -> document ids (all versions) for reconciliation."""

    @abstractmethod
    async def set_document_status(self, document_id: UUID, status: DocumentStatus) -> None: ...

    @abstractmethod
    async def set_acl(self, document_id: UUID, principals: list[str]) -> None: ...

    @abstractmethod
    async def delete_document(self, document_id: UUID) -> None:
        """Hard delete (cascades to chunks)."""

    @abstractmethod
    async def can_access(self, document_id: UUID, principals: list[str]) -> bool: ...

    # chunks
    @abstractmethod
    async def replace_chunks(self, document_id: UUID, chunks: Sequence[Chunk]) -> None: ...

    @abstractmethod
    async def get_chunks(self, chunk_ids: Sequence[UUID]) -> list[Chunk]: ...

    @abstractmethod
    async def get_document_chunks(self, document_id: UUID) -> list[Chunk]: ...

    # sync state
    @abstractmethod
    async def get_cursor(self, connector: str) -> str | None: ...

    @abstractmethod
    async def set_cursor(self, connector: str, cursor: str | None) -> None: ...

    @abstractmethod
    async def record_failure(self, failure: IngestionFailure) -> None: ...

    @abstractmethod
    async def list_failures(self, connector: str | None = None, limit: int = 100) -> list[IngestionFailure]: ...

    # conversations
    @abstractmethod
    async def create_conversation(self, user_id: str, title: str | None = None) -> ConversationRecord: ...

    @abstractmethod
    async def get_conversation(self, conversation_id: UUID) -> ConversationRecord | None: ...

    @abstractmethod
    async def list_conversations(self, user_id: str, limit: int = 50) -> list[ConversationRecord]: ...

    @abstractmethod
    async def add_message(self, message: MessageRecord) -> MessageRecord: ...

    @abstractmethod
    async def get_message(self, message_id: UUID) -> MessageRecord | None: ...

    @abstractmethod
    async def get_messages(self, conversation_id: UUID) -> list[MessageRecord]: ...

    @abstractmethod
    async def set_feedback(self, user_id: str, feedback: Feedback) -> None: ...

    @abstractmethod
    async def delete_conversation(self, conversation_id: UUID, user_id: str) -> bool:
        """Delete one conversation (cascading messages/feedback) if owned by user_id."""

    @abstractmethod
    async def delete_user_data(self, user_id: str) -> int:
        """GDPR erasure: delete conversations/messages of a user. Returns rows deleted."""

    @abstractmethod
    async def purge_conversations(self, older_than: datetime) -> int: ...

    # audit (append-only)
    @abstractmethod
    async def audit(self, event: AuditEvent) -> None: ...


# --------------------------------------------------------------------------- processing


class Parser(Component, ABC):
    @abstractmethod
    def supports(self, mime_type: str, filename: str | None = None) -> bool: ...

    @abstractmethod
    async def parse(
        self, content: bytes, mime_type: str, filename: str | None = None
    ) -> ParsedDocument: ...


class Chunker(Component, ABC):
    @abstractmethod
    async def chunk(self, document: DocumentRecord, parsed: ParsedDocument) -> list[Chunk]: ...


class Embedder(Component, ABC):
    model_name: str
    dimension: int

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]: ...


class VectorIndex(Component, ABC):
    @abstractmethod
    async def ensure_schema(self, dimension: int, model_name: str) -> None: ...

    @abstractmethod
    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None: ...

    @abstractmethod
    async def delete_document(self, document_id: UUID) -> None: ...

    @abstractmethod
    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None: ...

    @abstractmethod
    async def search(
        self, embedding: Sequence[float], filters: SearchFilters, k: int
    ) -> list[ScoredChunk]: ...


class LexicalIndex(Component, ABC):
    @abstractmethod
    async def ensure_schema(self) -> None: ...

    @abstractmethod
    async def upsert(self, chunks: Sequence[IndexedChunk]) -> None: ...

    @abstractmethod
    async def delete_document(self, document_id: UUID) -> None: ...

    @abstractmethod
    async def update_document_access(
        self, document_id: UUID, acl: list[str], status: DocumentStatus
    ) -> None: ...

    @abstractmethod
    async def search(self, query: str, filters: SearchFilters, k: int) -> list[ScoredChunk]: ...


class Reranker(Component, ABC):
    @abstractmethod
    async def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        """Return top_k candidates sorted by ``rerank_score`` (higher = better, ~0..1)."""


class LLM(Component, ABC):
    model_name: str

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        json_mode: bool = False,
    ) -> LLMResult: ...

    @abstractmethod
    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> AsyncIterator[LLMDelta]: ...


class Guardrail(Component):
    """Input/output checks. Default implementations allow everything."""

    async def check_input(self, text: str, user: User) -> GuardrailResult:
        return GuardrailResult(text=text)

    async def check_context(self, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        return list(chunks)

    async def check_output(
        self, text: str, context: Sequence[RetrievedChunk]
    ) -> GuardrailResult:
        return GuardrailResult(text=text)


# --------------------------------------------------------------------------- observability


class Span(ABC):
    @abstractmethod
    def set(self, **attributes: Any) -> None: ...

    @abstractmethod
    def event(self, name: str, **attributes: Any) -> None: ...


class Tracer(Component, ABC):
    @abstractmethod
    def span(self, name: str, **attributes: Any) -> AbstractAsyncContextManager[Span]:
        """Nested spans form one trace per request (question, rewrite, retrieval, llm...)."""
