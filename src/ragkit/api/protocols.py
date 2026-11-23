"""Structural types of the services the API consumes (implemented by other packages)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol
from uuid import UUID

from ragkit.core.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatStreamEvent,
    DocumentRecord,
    SyncReport,
    User,
)


class RAGServiceLike(Protocol):
    async def retrieve(
        self,
        question: str,
        user: User,
        *,
        history: Sequence[ChatMessage] = (),
        source_systems: list[str] | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> Any: ...

    async def answer(self, request: ChatRequest, user: User) -> ChatResponse: ...

    def stream(self, request: ChatRequest, user: User) -> AsyncIterator[ChatStreamEvent]: ...


class PipelineLike(Protocol):
    async def sync_connector(
        self, name: str, *, full: bool = False, via_queue: bool = False
    ) -> SyncReport: ...

    async def sync_all(self, *, full: bool = False) -> Any: ...

    async def reindex(self, document_ids: list[UUID] | None = None) -> int: ...

    async def ingest_bytes(
        self,
        *,
        content: bytes,
        filename: str,
        title: str | None = None,
        acl: list[str] | None = None,
        connector: str = "upload",
        metadata: dict[str, Any] | None = None,
    ) -> DocumentRecord: ...

    async def delete_document(self, document_id: UUID) -> None: ...
