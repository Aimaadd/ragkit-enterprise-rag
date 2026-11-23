"""Conversation retention."""

from __future__ import annotations

from datetime import timedelta

from ragkit.core.interfaces import MetadataStore
from ragkit.core.models import utcnow


async def apply_retention(metadata: MetadataStore, days: int) -> int:
    """Purge conversations (with messages and feedback) inactive for more than ``days`` days.

    Returns the number of conversations purged. ``days <= 0`` disables retention (returns 0).
    Audit events are never purged here.
    """
    if days <= 0:
        return 0
    return await metadata.purge_conversations(utcnow() - timedelta(days=days))
