"""Conversation history (always scoped to the authenticated user)."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response

from ragkit.api.auth import CurrentUser
from ragkit.api.deps import StoreDep
from ragkit.api.routes._util import safe_audit
from ragkit.core.interfaces import MetadataStore
from ragkit.core.models import ConversationRecord, MessageRecord, User

router = APIRouter(tags=["conversations"])


async def owned_conversation(
    store: MetadataStore, conversation_id: UUID, user: User
) -> ConversationRecord:
    """Foreign and unknown conversations are indistinguishable (404)."""
    conv = await store.get_conversation(conversation_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(status_code=404, detail="Conversation introuvable")
    return conv


@router.get("/conversations", response_model=list[ConversationRecord])
async def list_conversations(
    user: CurrentUser, store: StoreDep, limit: Annotated[int, Query(ge=1, le=200)] = 50
) -> list[ConversationRecord]:
    return await store.list_conversations(user.id, limit=limit)


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageRecord])
async def conversation_messages(
    conversation_id: UUID, user: CurrentUser, store: StoreDep
) -> list[MessageRecord]:
    await owned_conversation(store, conversation_id, user)
    return await store.get_messages(conversation_id)


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID, user: CurrentUser, store: StoreDep) -> Response:
    await owned_conversation(store, conversation_id, user)
    if not await store.delete_conversation(conversation_id, user.id):
        raise HTTPException(status_code=404, detail="Conversation introuvable")
    await safe_audit(store, user.id, "conversation_delete", [str(conversation_id)])
    return Response(status_code=204)
