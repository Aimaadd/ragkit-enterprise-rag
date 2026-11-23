"""Request-scoped context (request id) shared by logging, tracing and the API middleware."""

from __future__ import annotations

import sys
import uuid
from contextvars import ContextVar, Token

request_id_var: ContextVar[str | None] = ContextVar("ragkit_request_id", default=None)


def new_request_id() -> str:
    return uuid.uuid4().hex


def get_request_id() -> str | None:
    """Current request id: ours, else the one bound by the API middleware (if loaded)."""
    value = request_id_var.get()
    if value:
        return value
    middleware = sys.modules.get("ragkit.api.middleware")
    other = getattr(getattr(middleware, "request_id_var", None), "get", lambda: None)()
    return other if other and other != "-" else None


def set_request_id(request_id: str | None = None) -> Token[str | None]:
    """Bind a request id (generated if omitted) to the current context; returns a reset token."""
    return request_id_var.set(request_id or new_request_id())


def reset_request_id(token: Token[str | None]) -> None:
    request_id_var.reset(token)
