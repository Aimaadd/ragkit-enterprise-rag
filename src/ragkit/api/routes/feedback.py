"""User feedback: ratings and documentation-gap signals for document owners."""

from __future__ import annotations

import contextlib
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException

from ragkit.api.auth import CurrentUser
from ragkit.api.deps import StoreDep
from ragkit.api.routes._util import safe_audit
from ragkit.core.interfaces import MetadataStore
from ragkit.core.models import Feedback, MessageRecord
from ragkit.core.observability import get_logger

log = get_logger(__name__)
router = APIRouter(tags=["feedback"])

MAX_COMMENT_CHARS = 2000
GAP_KINDS = ("obsolete_source", "wrong_source")


async def _flagged_document_ids(
    store: MetadataStore, message: MessageRecord, feedback: Feedback
) -> list[UUID]:
    """Documents the user flagged: the cited chunk, else every document cited in the message."""
    if feedback.chunk_id is not None:
        for c in message.citations:
            if c.chunk_id == feedback.chunk_id:
                return [c.document_id]
        chunks = await store.get_chunks([feedback.chunk_id])
        return [chunks[0].document_id] if chunks else []
    return list(dict.fromkeys(c.document_id for c in message.citations))


@router.post("/feedback")
async def submit_feedback(
    feedback: Feedback, user: CurrentUser, store: StoreDep
) -> dict[str, Any]:
    if feedback.comment and len(feedback.comment) > MAX_COMMENT_CHARS:
        raise HTTPException(
            status_code=422, detail=f"Commentaire trop long (maximum {MAX_COMMENT_CHARS} caractères)."
        )
    message = await store.get_message(feedback.message_id)
    conversation = await store.get_conversation(message.conversation_id) if message else None
    if message is None or conversation is None or conversation.user_id != user.id:
        raise HTTPException(status_code=404, detail="Message introuvable")
    if message.role != "assistant":
        raise HTTPException(status_code=422, detail="Seules les réponses peuvent être évaluées.")

    await store.set_feedback(user.id, feedback)
    with contextlib.suppress(ImportError):
        from ragkit.observability.metrics import observe_feedback

        observe_feedback(feedback.score, feedback.kind)
    await safe_audit(
        store,
        user.id,
        "feedback",
        [str(feedback.message_id)],
        score=feedback.score,
        kind=feedback.kind,
    )

    if feedback.kind in GAP_KINDS:
        for doc_id in await _flagged_document_ids(store, message, feedback):
            document = await store.get_document(doc_id)
            owner = document.owner if document else None
            log.warning(
                "documentation gap: %s flagged document %s (owner=%s, title=%r, comment=%r)",
                feedback.kind,
                doc_id,
                owner or "unknown",
                document.title if document else None,
                (feedback.comment or "")[:200],
            )
            await safe_audit(
                store,
                user.id,
                "documentation_gap",
                [str(doc_id)],
                kind=feedback.kind,
                owner=owner,
                message_id=str(feedback.message_id),
                comment=(feedback.comment or "")[:500],
            )
    return {"status": "ok"}
