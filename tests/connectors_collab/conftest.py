"""Fixtures for the collaboration connectors: a tiny HTTP router on httpx.MockTransport."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from ragkit.core.config import ConnectorConfig
from ragkit.core.models import ConnectorEvent, EventKind


class Router:
    """Route table for ``httpx.MockTransport``; responses may be callables of the request."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, re.Pattern[str], Any]] = []
        self.calls: list[httpx.Request] = []

    def add(self, method: str, pattern: str, response: Any) -> None:
        self.routes.append((method.upper(), re.compile(pattern), response))

    def get(self, pattern: str, response: Any) -> None:
        self.add("GET", pattern, response)

    def post(self, pattern: str, response: Any) -> None:
        self.add("POST", pattern, response)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        path = request.url.path
        for method, pattern, response in self.routes:
            if method == request.method and pattern.fullmatch(path):
                if callable(response):
                    response = response(request)
                if isinstance(response, httpx.Response):
                    return response
                if isinstance(response, bytes):
                    return httpx.Response(200, content=response)
                if isinstance(response, tuple):
                    status, body = response
                    return httpx.Response(status, json=body)
                return httpx.Response(200, json=response)
        return httpx.Response(404, json={"error": f"no route for {request.method} {path}"})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def paths(self, method: str = "GET") -> list[str]:
        return [r.url.path for r in self.calls if r.method == method]

    def body(self, request: httpx.Request) -> Any:
        return json.loads(request.content or b"null")


@pytest.fixture
def router() -> Router:
    return Router()


@pytest.fixture
def make_config() -> Callable[..., ConnectorConfig]:
    def factory(type_: str, name: str = "test", **kwargs: Any) -> ConnectorConfig:
        options = kwargs.pop("options", {})
        options.setdefault("max_retries", 0)
        return ConnectorConfig(name=name, type=type_, options=options, **kwargs)

    return factory


async def _collect(connector: Any, cursor: str | None = None) -> list[ConnectorEvent]:
    return [event async for event in connector.sync(cursor)]


@pytest.fixture
def collect() -> Callable[..., Any]:
    return _collect


@pytest.fixture
def by_kind() -> Callable[[list[ConnectorEvent]], dict[str, list[ConnectorEvent]]]:
    def group(events: list[ConnectorEvent]) -> dict[str, list[ConnectorEvent]]:
        out: dict[str, list[ConnectorEvent]] = {k.value: [] for k in EventKind}
        for e in events:
            out[e.kind.value].append(e)
        return out

    return group
