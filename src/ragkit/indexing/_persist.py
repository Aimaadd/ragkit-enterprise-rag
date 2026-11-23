"""Atomic file persistence with debounced saves, for the in-memory indexes."""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from ragkit.core.observability import get_logger

log = get_logger(__name__)


def atomic_write(path: Path, writer: Callable[[object], None]) -> None:
    """Write via a temp file in the same directory, then ``os.replace`` (atomic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


class Debouncer:
    """Saves at most once per ``delay`` seconds.

    ``prepare`` runs on the event loop and returns a snapshot-writing callable, which is then
    executed in a thread (so the index can keep mutating while the file is written).
    """

    def __init__(self, prepare: Callable[[], Callable[[], None]], delay: float):
        self._prepare = prepare
        self._delay = delay
        self._handle: asyncio.TimerHandle | None = None
        self._task: asyncio.Task | None = None  # keeps a reference to the running flush
        self._lock = asyncio.Lock()
        self.dirty = False

    def touch(self) -> None:
        self.dirty = True
        if self._handle is not None or self._delay < 0:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._handle = loop.call_later(self._delay, self._fire)

    def _fire(self) -> None:
        self._handle = None
        self._task = asyncio.ensure_future(self.flush())

    async def flush(self) -> None:
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        async with self._lock:
            if not self.dirty:
                return
            self.dirty = False
            try:
                await asyncio.to_thread(self._prepare())
            except Exception:
                self.dirty = True
                log.exception("Could not persist index")
