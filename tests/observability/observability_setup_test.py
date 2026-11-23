from __future__ import annotations

import io
import json
import logging

import pytest

from ragkit.core.config import Settings
from ragkit.observability.redact import REDACTED, redact, redact_text
from ragkit.observability.setup import (
    configure_logging,
    reset_request_id,
    set_request_id,
)


@pytest.fixture(autouse=True)
def _restore_root():
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def _settings(**obs) -> Settings:
    return Settings.model_validate({"observability": obs})


def test_json_logging_with_request_id_and_extras():
    buf = io.StringIO()
    configure_logging(_settings(log_json=True, log_level="INFO"), stream=buf)
    token = set_request_id("req-123")
    try:
        logging.getLogger("ragkit.test").info("hello %s", "world", extra={"route": "/v1/chat"})
    finally:
        reset_request_id(token)
    line = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert line["message"] == "hello world"
    assert line["request_id"] == "req-123"
    assert line["route"] == "/v1/chat"
    assert line["level"] == "INFO" and line["logger"] == "ragkit.test"


def test_text_logging_and_level():
    buf = io.StringIO()
    configure_logging(_settings(log_level="WARNING"), stream=buf)
    log = logging.getLogger("ragkit.test2")
    log.info("hidden")
    log.warning("shown")
    out = buf.getvalue()
    assert "shown" in out and "hidden" not in out
    assert "[-]" in out  # no request id outside a request


def test_secrets_are_redacted_in_messages_and_extras():
    buf = io.StringIO()
    configure_logging(_settings(log_json=True), stream=buf)
    logging.getLogger("ragkit.sec").error(
        "connect postgresql://rag:hunter2@db/rag with Bearer abcdefghijklmnop",
        extra={"api_key": "sk-abcdefghijklmnopqrstuvwxyz", "headers": {"Authorization": "x"}},
    )
    text = buf.getvalue()
    assert "hunter2" not in text and "abcdefghijklmnop" not in text
    assert "sk-abcdef" not in text
    assert REDACTED in text


def test_configure_logging_is_idempotent():
    buf = io.StringIO()
    configure_logging(_settings(), stream=buf)
    configure_logging(_settings(), stream=buf)
    tagged = [h for h in logging.getLogger().handlers if getattr(h, "_ragkit_handler", False)]
    assert len(tagged) == 1


def test_exception_is_serialised_and_redacted():
    buf = io.StringIO()
    configure_logging(_settings(log_json=True), stream=buf)
    try:
        raise RuntimeError("password=topsecret")
    except RuntimeError:
        logging.getLogger("ragkit.exc").exception("failed")
    payload = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert "RuntimeError" in payload["exception"]
    assert "topsecret" not in payload["exception"]


def test_redact_helpers():
    assert redact({"tokens_in": 5, "password": "x", "nested": {"api_key": "y"}}) == {
        "tokens_in": 5, "password": REDACTED, "nested": {"api_key": REDACTED},
    }
    assert redact({"passages": ["a"]}) == {"passages": ["a"]}
    assert "AKIAABCDEFGHIJKLMNOP" not in redact_text("key AKIAABCDEFGHIJKLMNOP")
    assert redact_text("Quel est le plafond repas ?") == "Quel est le plafond repas ?"


def test_request_id_falls_back_to_api_middleware_var(monkeypatch):
    import sys
    from contextvars import ContextVar
    from types import ModuleType

    from ragkit.observability.context import get_request_id

    fake = ModuleType("ragkit.api.middleware")
    fake.request_id_var = ContextVar("rid", default="-")
    monkeypatch.setitem(sys.modules, "ragkit.api.middleware", fake)
    assert get_request_id() is None  # "-" is the middleware's "no request" marker
    token = fake.request_id_var.set("abc")
    try:
        assert get_request_id() == "abc"
    finally:
        fake.request_id_var.reset(token)
