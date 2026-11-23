"""Pure-ASGI middleware (safe with streaming responses): request id, timing, security headers."""

from __future__ import annotations

import json
import re
import time
import uuid
from contextvars import ContextVar

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragkit.api import _compat
from ragkit.core.observability import get_logger

log = get_logger(__name__)

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

UI_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)
_ID_SEGMENT = re.compile(
    r"/(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{24,})"
)
_NO_CSP_PREFIXES = ("/docs", "/redoc", "/openapi.json")


class RequestContextMiddleware:
    """Assigns ``X-Request-ID``, records latency metrics and adds hardening headers.

    Unhandled exceptions are turned into an opaque JSON 500 (details stay in the logs).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        incoming = headers.get("x-request-id", "")
        request_id = incoming if _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(request_id)
        path: str = scope["path"]
        secure = scope.get("scheme") == "https" or headers.get("x-forwarded-proto") == "https"
        started = time.perf_counter()
        status = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                out = list(message.get("headers", []))
                extra = {
                    "x-request-id": request_id,
                    "x-content-type-options": "nosniff",
                    "x-frame-options": "DENY",
                    "referrer-policy": "no-referrer",
                }
                if secure:
                    extra["strict-transport-security"] = "max-age=63072000; includeSubDomains"
                if path.startswith("/v1") or path in ("/readyz", "/metrics"):
                    extra["cache-control"] = "no-store"
                if not path.startswith(_NO_CSP_PREFIXES):
                    extra["content-security-policy"] = UI_CSP
                present = {k.lower() for k, _ in out}
                out.extend(
                    (k.encode(), v.encode()) for k, v in extra.items() if k.encode() not in present
                )
                message = {**message, "headers": out}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            log.exception("Unhandled error on %s %s [%s]", scope["method"], path, request_id)
            if response_started:
                raise
            body = json.dumps(
                {
                    "error": {
                        "code": "internal_error",
                        "message": "Erreur interne du serveur.",
                        "request_id": request_id,
                    }
                }
            ).encode()
            await send_wrapper(
                {
                    "type": "http.response.start",
                    "status": 500,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
        finally:
            # Low-cardinality label: ids collapsed, unknown routes grouped.
            label = _ID_SEGMENT.sub("/{id}", path) if scope.get("route") else "unmatched"
            _compat.observe_request(label, status, time.perf_counter() - started)
            request_id_var.reset(token)
