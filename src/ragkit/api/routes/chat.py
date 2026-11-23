"""Chat (answer or SSE stream), retrieval-only search."""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ragkit.api import _compat
from ragkit.api.auth import CurrentUser
from ragkit.api.deps import RagDep, SettingsDep, StoreDep
from ragkit.api.ratelimit import RateLimitedUser
from ragkit.api.routes._util import safe_audit
from ragkit.api.sse import sse_stream
from ragkit.core.errors import AccessDeniedError
from ragkit.core.models import ChatMessage, ChatRequest, ChatResponse, ChatStreamEvent
from ragkit.core.observability import get_logger

log = get_logger(__name__)
router = APIRouter(tags=["chat"])

MAX_HISTORY_MESSAGES = 20


def validate_question(question: str, max_chars: int) -> str:
    question = question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="La question ne peut pas être vide.")
    if len(question) > max_chars:
        raise HTTPException(
            status_code=422,
            detail=f"Question trop longue ({len(question)} caractères, maximum {max_chars}).",
        )
    return question


def sanitize_history(history: list[ChatMessage]) -> list[ChatMessage]:
    """Client-supplied history is untrusted: no system role, bounded size."""
    return [m for m in history if m.role != "system"][-MAX_HISTORY_MESSAGES:]


class _Empty:
    def __aiter__(self) -> _Empty:
        return self

    async def __anext__(self) -> ChatStreamEvent:
        raise StopAsyncIteration


@router.post("/chat", response_model=ChatResponse, responses={200: {"content": {"text/event-stream": {}}}})
async def chat(
    body: ChatRequest, request: Request, user: RateLimitedUser, rag: RagDep, settings: SettingsDep
) -> Any:
    """Answer a question. ``stream=true`` (default) returns ``text/event-stream``."""
    body.question = validate_question(body.question, settings.api.max_question_chars)
    body.history = sanitize_history(body.history)

    if not body.stream:
        started = time.perf_counter()
        response = await rag.answer(body, user)
        _compat.observe_chat(
            response.answered,
            time.perf_counter() - started,
            response.tokens_in,
            response.tokens_out,
            response.model,
        )
        return response

    # Pull the first event now so that access errors become a regular HTTP 403. RAGService
    # reports them as an `error` event (code=access_denied) before anything else is emitted.
    events = rag.stream(body, user).__aiter__()
    try:
        first: ChatStreamEvent | None = await events.__anext__()
    except StopAsyncIteration:
        first, events = None, _Empty()  # type: ignore[assignment]
    if (
        first is not None
        and first.event == "error"
        and isinstance(first.data, dict)
        and first.data.get("code") == "access_denied"
    ):
        raise AccessDeniedError("conversation")
    return StreamingResponse(
        sse_stream(request, events, first=first),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


class SearchRequest(BaseModel):
    query: str
    k: int | None = Field(default=None, ge=1, le=100)
    source_systems: list[str] | None = None
    metadata_filters: dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    rank: int
    chunk_id: UUID
    document_id: UUID
    title: str | None = None
    url: str | None = None
    version: str | None = None
    section_path: str | None = None
    page: int | None = None
    source_system: str | None = None
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    content: str


class SearchResponse(BaseModel):
    query: str
    rewritten_question: str | None = None
    below_threshold: bool = False
    candidates: int = 0
    results: list[SearchHit]


def _count(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(value)
    except TypeError:
        return int(value)


@router.post("/search", response_model=SearchResponse)
async def search(
    body: SearchRequest, user: CurrentUser, rag: RagDep, settings: SettingsDep, store: StoreDep
) -> SearchResponse:
    """Retrieval only (no generation): debugging and degraded mode when the LLM is down."""
    query = validate_question(body.query, settings.api.max_question_chars)
    result = await rag.retrieve(
        query, user, source_systems=body.source_systems, metadata_filters=body.metadata_filters
    )
    top = list(result.top)[: body.k] if body.k else list(result.top)
    hits = [
        SearchHit(
            rank=i,
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            title=c.title,
            url=c.url,
            version=c.version,
            section_path=c.section_path,
            page=c.page,
            source_system=c.source_system,
            score=c.score,
            dense_rank=c.dense_rank,
            lexical_rank=c.lexical_rank,
            fused_score=c.fused_score,
            rerank_score=c.rerank_score,
            content=c.content,
        )
        for i, c in enumerate(top, start=1)
    ]
    await safe_audit(
        store,
        user.id,
        "search",
        sorted({str(h.document_id) for h in hits}),
        query_chars=len(query),
    )
    return SearchResponse(
        query=query,
        rewritten_question=getattr(result, "rewritten_question", None),
        below_threshold=bool(getattr(result, "below_threshold", False)),
        candidates=_count(getattr(result, "candidates", None)),
        results=hits,
    )
