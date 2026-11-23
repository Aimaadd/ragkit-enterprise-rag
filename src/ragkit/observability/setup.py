"""Logging setup: level, optional JSON output, request id, secret redaction.

``configure_logging(settings)`` is idempotent and meant to be called once at process start
(API startup, CLI, workers). It installs a single handler on the root logger, tagged so a
second call replaces it instead of duplicating output.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from ragkit.core.config import Settings
from ragkit.observability.context import (
    get_request_id,
    new_request_id,
    request_id_var,
    reset_request_id,
    set_request_id,
)
from ragkit.observability.redact import redact, redact_text

__all__ = [
    "JsonFormatter",
    "RedactingFilter",
    "RequestIdFilter",
    "configure_logging",
    "get_request_id",
    "new_request_id",
    "request_id_var",
    "reset_request_id",
    "set_request_id",
]

_HANDLER_TAG = "_ragkit_handler"
_STANDARD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}
TEXT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s [%(request_id)s] %(message)s"


class RequestIdFilter(logging.Filter):
    """Adds ``record.request_id`` from the contextvar (``-`` outside a request)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


class RedactingFilter(logging.Filter):
    """Masks secrets in the message and in extra attributes before any formatter runs."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # malformed format string: keep the record, never raise
            message = str(record.msg)
        record.msg = redact_text(message)
        record.args = None
        for key, value in list(record.__dict__.items()):
            if key not in _STANDARD and key != "request_id":
                record.__dict__[key] = redact(value, key=key)
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ts, level, logger, message, request_id, extras, exception."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or get_request_id(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD and key != "request_id":
                payload[key] = value
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(settings: Settings | None = None, *, stream: Any = None) -> None:
    """Configure root logging from ``settings.observability`` (log_level, log_json)."""
    obs = settings.observability if settings is not None else None
    level = getattr(logging, (obs.log_level if obs else "INFO").upper(), logging.INFO)
    json_output = bool(obs and obs.log_json)

    handler = logging.StreamHandler(stream or sys.stderr)
    setattr(handler, _HANDLER_TAG, True)
    handler.setFormatter(JsonFormatter() if json_output else logging.Formatter(TEXT_FORMAT))
    handler.addFilter(RequestIdFilter())
    handler.addFilter(RedactingFilter())

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, _HANDLER_TAG, False):
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)
    # noisy client libraries must not leak request payloads at DEBUG
    for name in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(name).setLevel(max(level, logging.INFO))
