from __future__ import annotations

import hashlib
from typing import Any

from ragkit.core.interfaces import MetadataStore
from ragkit.core.models import AuditEvent
from ragkit.core.observability import get_logger

log = get_logger(__name__)


async def safe_audit(
    store: MetadataStore,
    user_id: str,
    action: str,
    resource_ids: list[str] | None = None,
    **details: Any,
) -> None:
    """Append an audit event; an audit failure must not break the user-facing request."""
    try:
        await store.audit(
            AuditEvent(
                user_id=user_id, action=action, resource_ids=resource_ids or [], details=details
            )
        )
    except Exception:
        log.exception("Audit write failed (action=%s)", action)


def pseudonymize(value: str) -> str:
    """Stable short hash, used where an audit trail must not retain the raw identifier."""
    return hashlib.sha256(value.encode()).hexdigest()[:16]
