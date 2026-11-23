"""In-memory registry of admin background jobs (sync, reindex)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_core import to_jsonable_python

from ragkit.core.models import utcnow
from ragkit.core.observability import get_logger

log = get_logger(__name__)

MAX_JOBS = 200


class Job(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    kind: str
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"] = "pending"
    params: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: Any = None
    error: str | None = None


class JobRegistry:
    """Runs coroutines as asyncio tasks and tracks their outcome. Not persisted."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def submit(
        self,
        kind: str,
        factory: Callable[[], Awaitable[Any]],
        params: dict[str, Any] | None = None,
    ) -> Job:
        job = Job(kind=kind, params=params or {})
        self._jobs[job.id] = job
        self._prune()
        self._tasks[job.id] = asyncio.create_task(self._run(job, factory), name=f"job-{job.id}")
        return job

    async def _run(self, job: Job, factory: Callable[[], Awaitable[Any]]) -> None:
        job.status = "running"
        job.started_at = utcnow()
        try:
            job.result = to_jsonable_python(await factory(), fallback=str)
            job.status = "succeeded"
        except asyncio.CancelledError:
            job.status = "cancelled"
            raise
        except Exception as exc:
            log.exception("Job %s (%s) failed", job.id, job.kind)
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            job.finished_at = utcnow()
            self._tasks.pop(job.id, None)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def _prune(self) -> None:
        if len(self._jobs) <= MAX_JOBS:
            return
        finished = [j for j in self._jobs.values() if j.id not in self._tasks]
        finished.sort(key=lambda j: j.created_at)
        for job in finished[: len(self._jobs) - MAX_JOBS]:
            self._jobs.pop(job.id, None)

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
