from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ragkit.core.interfaces import Span, Tracer


class NoopSpan(Span):
    def set(self, **attributes: Any) -> None:
        return None

    def event(self, name: str, **attributes: Any) -> None:
        return None


class NoopTracer(Tracer):
    @asynccontextmanager
    async def span(self, name: str, **attributes: Any) -> AsyncIterator[Span]:
        yield NoopSpan()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith("ragkit") else f"ragkit.{name}")
