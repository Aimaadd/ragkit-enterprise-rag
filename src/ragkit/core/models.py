"""Domain models shared by every component. This file is the contract between modules."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


PUBLIC_PRINCIPAL = "public"


class DocumentStatus(StrEnum):
    ACTIVE = "active"
    OBSOLETE = "obsolete"
    DRAFT = "draft"
    DELETED = "deleted"


# --------------------------------------------------------------------------- connectors


class SourceDocument(BaseModel):
    """A document as fetched from a source system, before parsing."""

    source_system: str  # e.g. "sharepoint", "confluence", "filesystem"
    source_id: str  # stable id in the source system
    title: str
    content: bytes
    mime_type: str = "application/octet-stream"
    filename: str | None = None
    url: str | None = None
    version: str | None = None
    status: DocumentStatus = DocumentStatus.ACTIVE
    valid_from: date | None = None
    valid_to: date | None = None
    owner: str | None = None
    language: str | None = None
    acl: list[str] = Field(default_factory=list)  # empty -> connector default_acl
    source_updated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def content_hash(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


class EventKind(StrEnum):
    UPSERT = "upsert"  # new or modified document, `document` is set
    DELETE = "delete"  # removed at the source
    ACL_UPDATE = "acl_update"  # permissions changed only, `acl` is set
    SEEN = "seen"  # still exists and unchanged since cursor (used for reconciliation)


class ConnectorEvent(BaseModel):
    kind: EventKind
    connector: str  # connector instance name (from config)
    source_system: str
    source_id: str
    document: SourceDocument | None = None
    acl: list[str] | None = None
    occurred_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- storage


class DocumentRecord(BaseModel):
    """A document as persisted in the metadata store."""

    id: UUID = Field(default_factory=uuid4)
    connector: str | None = None
    source_system: str
    source_id: str
    title: str
    url: str | None = None
    version: str | None = None
    status: DocumentStatus = DocumentStatus.ACTIVE
    valid_from: date | None = None
    valid_to: date | None = None
    owner: str | None = None
    language: str | None = None
    mime_type: str | None = None
    content_hash: str
    raw_object_key: str
    acl: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_updated_at: datetime | None = None
    updated_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- parsing / chunking


class BlockType(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    CODE = "code"
    IMAGE = "image"  # caption / alt text
    QA = "qa"  # FAQ question/answer pair


class Block(BaseModel):
    type: BlockType
    text: str  # markdown text of the block
    level: int | None = None  # heading level (1..6)
    page: int | None = None
    heading_path: list[str] = Field(default_factory=list)  # enclosing headings


class ParsedDocument(BaseModel):
    """Normalized parser output: structured markdown."""

    title: str | None = None
    markdown: str
    blocks: list[Block] = Field(default_factory=list)
    language: str | None = None
    page_count: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


ChunkKind = Literal["chunk", "summary", "question"]


class Chunk(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    document_id: UUID
    chunk_index: int
    content: str  # text given to the LLM (prefixed with title + breadcrumb)
    embedding_text: str | None = None  # text to embed when different (contextual prefix...)
    section_path: str | None = None  # "Chapitre > Section > Sous-section"
    page: int | None = None
    token_count: int | None = None
    kind: ChunkKind = "chunk"
    parent_id: UUID | None = None  # for questions/summaries -> chunk they point to
    metadata: dict[str, Any] = Field(default_factory=dict)

    def text_for_embedding(self) -> str:
        return self.embedding_text or self.content


class IndexedChunk(Chunk):
    """Chunk + denormalized document fields needed for filtering at search time."""

    embedding: list[float] | None = None
    embedding_model: str | None = None
    acl: list[str] = Field(default_factory=list)
    status: DocumentStatus = DocumentStatus.ACTIVE
    source_system: str
    language: str | None = None
    title: str
    url: str | None = None
    version: str | None = None
    valid_from: date | None = None
    valid_to: date | None = None
    doc_metadata: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- retrieval


class SearchFilters(BaseModel):
    """Filters applied INSIDE the search query (never after generation)."""

    principals: list[str]  # caller's principals; a chunk matches if its ACL intersects
    statuses: list[DocumentStatus] = Field(default_factory=lambda: [DocumentStatus.ACTIVE])
    source_systems: list[str] | None = None
    document_ids: list[UUID] | None = None
    languages: list[str] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)  # equality on doc/chunk metadata
    valid_at: date | None = None  # valid_from <= valid_at <= valid_to (nulls = unbounded)
    kinds: list[ChunkKind] | None = None


class ScoredChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID
    score: float
    content: str
    section_path: str | None = None
    page: int | None = None
    kind: ChunkKind = "chunk"
    parent_id: UUID | None = None
    title: str | None = None
    url: str | None = None
    version: str | None = None
    source_system: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(ScoredChunk):
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    document_date: date | None = None


# --------------------------------------------------------------------------- users / chat


class User(BaseModel):
    id: str
    email: str | None = None
    name: str | None = None
    groups: list[str] = Field(default_factory=list)
    is_admin: bool = False

    def principals(self) -> list[str]:
        seen: dict[str, None] = {}
        for p in [*self.groups, PUBLIC_PRINCIPAL, f"user:{self.id}"]:
            seen[p] = None
        return list(seen)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str
    conversation_id: UUID | None = None
    history: list[ChatMessage] = Field(default_factory=list)
    source_systems: list[str] | None = None
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    stream: bool = True


class Citation(BaseModel):
    index: int  # the [n] used in the answer
    chunk_id: UUID
    document_id: UUID
    title: str | None = None
    url: str | None = None
    version: str | None = None
    section_path: str | None = None
    page: int | None = None
    snippet: str | None = None


class ChatResponse(BaseModel):
    answer: str
    answered: bool  # False when the system says "I don't know"
    citations: list[Citation] = Field(default_factory=list)
    conversation_id: UUID | None = None
    message_id: UUID | None = None
    rewritten_question: str | None = None
    model: str | None = None
    latency_ms: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


class ChatStreamEvent(BaseModel):
    """Server-sent events emitted by RAGService.stream: status* token* citations done | error."""

    event: Literal["status", "token", "citations", "done", "error"]
    data: Any = None


class LLMResult(BaseModel):
    text: str
    model: str
    tokens_in: int | None = None
    tokens_out: int | None = None
    finish_reason: str | None = None
    latency_ms: int | None = None


class LLMDelta(BaseModel):
    text: str = ""
    finish_reason: str | None = None
    tokens_in: int | None = None  # usually only on the last delta
    tokens_out: int | None = None


class GuardrailResult(BaseModel):
    allowed: bool = True
    text: str  # possibly redacted text
    reasons: list[str] = Field(default_factory=list)


class ConversationRecord(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    user_id: str
    title: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class MessageRecord(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    conversation_id: UUID
    role: Literal["user", "assistant"]
    content: str
    retrieved_chunk_ids: list[UUID] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    model: str | None = None
    latency_ms: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    feedback: int | None = None  # -1, 0, 1
    feedback_comment: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class Feedback(BaseModel):
    message_id: UUID
    score: Literal[-1, 0, 1] = 0
    comment: str | None = None
    kind: Literal["rating", "obsolete_source", "wrong_source"] = "rating"
    chunk_id: UUID | None = None  # the source flagged, for obsolete/wrong_source


class AuditEvent(BaseModel):
    """Append-only audit trail: who asked what and which sources were exposed."""

    id: UUID = Field(default_factory=uuid4)
    user_id: str
    action: str  # chat | document_view | feedback | admin_reindex | ...
    resource_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- ingestion


class IngestionFailure(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    connector: str
    source_id: str
    stage: str  # fetch | parse | clean | chunk | enrich | embed | upsert
    error: str
    attempts: int = 1
    created_at: datetime = Field(default_factory=utcnow)


class SyncReport(BaseModel):
    connector: str
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    upserted: int = 0
    unchanged: int = 0
    deleted: int = 0
    acl_updated: int = 0
    failed: int = 0
    errors: list[str] = Field(default_factory=list)
    cursor: str | None = None


class QueueMessage(BaseModel):
    id: str
    topic: str
    payload: dict[str, Any]
    attempts: int = 1
