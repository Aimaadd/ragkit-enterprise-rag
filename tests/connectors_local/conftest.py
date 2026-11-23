from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from ragkit.core.config import ConnectorConfig
from ragkit.core.interfaces import Connector
from ragkit.core.models import ConnectorEvent, EventKind


@pytest.fixture
def collect() -> Callable[..., Awaitable[dict[EventKind, dict[str, ConnectorEvent]]]]:
    """Run one sync; returns {kind: {source_id: event}} (all events in `all`-order lost)."""

    async def run(
        connector: Connector, cursor: str | None = None
    ) -> dict[EventKind, dict[str, ConnectorEvent]]:
        out: dict[EventKind, dict[str, ConnectorEvent]] = {k: {} for k in EventKind}
        async for event in connector.sync(cursor):
            out[event.kind][event.source_id] = event
        return out

    return run


@pytest.fixture
def make_config() -> Callable[..., ConnectorConfig]:
    def factory(type_: str, name: str | None = None, **kwargs: Any) -> ConnectorConfig:
        options = kwargs.pop("options", {})
        return ConnectorConfig(name=name or f"test-{type_}", type=type_, options=options, **kwargs)

    return factory
