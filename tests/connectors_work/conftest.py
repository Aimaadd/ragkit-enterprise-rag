"""Fixtures shared by the ticketing / dev / chat connector tests (no network: MockTransport)."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from ragkit.core.config import ConnectorConfig
from ragkit.core.models import ConnectorEvent, EventKind


class Router:
    """Tiny request router for ``httpx.MockTransport``; the latest added matching route wins."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, str, Callable[[httpx.Request], bool] | None, Any]] = []
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def add(
        self,
        path: str,
        body: Any = None,
        *,
        method: str = "GET",
        status: int = 200,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        when: Callable[[httpx.Request], bool] | None = None,
    ) -> None:
        """``body`` is JSON, or a callable ``request -> JSON | httpx.Response``."""
        self.routes.insert(0, (method, path, when, (body, status, content, headers or {})))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        for method, path, when, (body, status, content, headers) in self.routes:
            if request.method != method or request.url.path != path:
                continue
            if when and not when(request):
                continue
            if callable(body):
                body = body(request)
                if isinstance(body, httpx.Response):
                    return body
            if content is not None:
                return httpx.Response(status, content=content, headers=headers)
            return httpx.Response(status, json=body, headers=headers)
        return httpx.Response(404, json={"error": f"no route for {request.method} {request.url}"})

    def calls(self, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == path]

    def param(self, request: httpx.Request, name: str, default: str | None = None) -> str | None:
        return request.url.params.get(name, default)


@pytest.fixture
def router() -> Router:
    return Router()


@pytest.fixture
def cfg() -> Callable[..., ConnectorConfig]:
    def make(kind: str, *, default_acl: list[str] | None = None, **options: Any) -> ConnectorConfig:
        return ConnectorConfig(
            name=f"{kind}-test",
            type=kind,
            options=options,
            default_acl=default_acl or ["group:everyone"],
            metadata={"env": "test"},
        )

    return make


Collected = tuple[list[ConnectorEvent], str | None]


@pytest.fixture
def collect() -> Callable[..., Awaitable[Collected]]:
    async def run(connector: Any, cursor: str | None = None) -> Collected:
        events = [e async for e in connector.sync(cursor)]
        return events, connector.next_cursor()

    return run


def by_id(events: list[ConnectorEvent]) -> dict[str, ConnectorEvent]:
    return {e.source_id: e for e in events}


def kinds(events: list[ConnectorEvent]) -> dict[str, str]:
    return {e.source_id: e.kind.value for e in events}


def text(event: ConnectorEvent) -> str:
    assert event.kind is EventKind.UPSERT and event.document
    return event.document.content.decode()


def cursor_of(raw: str | None) -> dict[str, Any]:
    assert raw
    return json.loads(raw)


@pytest.fixture
def h() -> SimpleNamespace:
    """Assertion helpers (conftest functions cannot be imported with importlib mode)."""
    return SimpleNamespace(by_id=by_id, kinds=kinds, text=text, cursor_of=cursor_of)
