"""Admin endpoints: sync, reindex, connectors, failures, retention, job status."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ragkit.api.auth import AdminUser, require_admin
from ragkit.api.deps import JobsDep, PipelineDep, ServicesDep, SettingsDep, StoreDep
from ragkit.api.jobs import Job
from ragkit.api.routes._util import safe_audit
from ragkit.core.models import IngestionFailure, utcnow

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])

HEALTHCHECK_TIMEOUT = 10.0


class SyncRequest(BaseModel):
    connector: str | None = None
    full: bool = False
    via_queue: bool = False


class ReindexRequest(BaseModel):
    document_ids: list[UUID] | None = None


class PurgeRequest(BaseModel):
    days: int | None = Field(default=None, ge=1)


class JobAccepted(BaseModel):
    job_id: str
    status: str


@router.post("/sync", status_code=202, response_model=JobAccepted)
async def sync(
    body: SyncRequest,
    user: AdminUser,
    pipeline: PipelineDep,
    jobs: JobsDep,
    settings: SettingsDep,
    store: StoreDep,
) -> JobAccepted:
    if body.connector and body.connector not in {c.name for c in settings.connectors}:
        raise HTTPException(status_code=404, detail="Connecteur inconnu")

    async def run() -> Any:
        if body.connector:
            return await pipeline.sync_connector(
                body.connector, full=body.full, via_queue=body.via_queue
            )
        return await pipeline.sync_all(full=body.full)

    job = jobs.submit("sync", run, body.model_dump())
    await safe_audit(store, user.id, "admin_sync", [body.connector or "*"], full=body.full)
    return JobAccepted(job_id=job.id, status=job.status)


@router.post("/reindex", status_code=202, response_model=JobAccepted)
async def reindex(
    body: ReindexRequest, user: AdminUser, pipeline: PipelineDep, jobs: JobsDep, store: StoreDep
) -> JobAccepted:
    async def run() -> dict[str, int]:
        return {"reindexed": await pipeline.reindex(body.document_ids)}

    job = jobs.submit("reindex", run, body.model_dump(mode="json"))
    await safe_audit(
        store,
        user.id,
        "admin_reindex",
        [str(i) for i in body.document_ids or []] or ["*"],
    )
    return JobAccepted(job_id=job.id, status=job.status)


@router.get("/jobs", response_model=list[Job])
async def list_jobs(jobs: JobsDep) -> list[Job]:
    return jobs.list()


@router.get("/jobs/{job_id}", response_model=Job)
async def get_job(job_id: str, jobs: JobsDep) -> Job:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job introuvable")
    return job


async def _healthcheck(connector: Any) -> bool | None:
    if connector is None:
        return None
    try:
        return bool(await asyncio.wait_for(connector.healthcheck(), HEALTHCHECK_TIMEOUT))
    except Exception:
        return False


@router.get("/connectors")
async def connectors(
    settings: SettingsDep, services: ServicesDep, store: StoreDep
) -> list[dict[str, Any]]:
    instances = getattr(services, "connectors", {}) or {}
    cursors = await asyncio.gather(
        *(store.get_cursor(c.name) for c in settings.connectors), return_exceptions=True
    )
    health = await asyncio.gather(*(_healthcheck(instances.get(c.name)) for c in settings.connectors))
    return [
        {
            "name": c.name,
            "type": c.type,
            "enabled": c.enabled,
            "schedule": c.schedule,
            "cursor": None if isinstance(cur, BaseException) else cur,
            "healthcheck": ok,
        }
        for c, cur, ok in zip(settings.connectors, cursors, health, strict=True)
    ]


@router.get("/failures", response_model=list[IngestionFailure])
async def failures(
    store: StoreDep,
    connector: str | None = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[IngestionFailure]:
    return await store.list_failures(connector, limit=limit)


@router.post("/purge-conversations")
async def purge_conversations(
    user: AdminUser, store: StoreDep, settings: SettingsDep, body: PurgeRequest | None = None
) -> dict[str, int]:
    days = (body.days if body and body.days else None) or settings.api.conversation_retention_days
    purged = await store.purge_conversations(utcnow() - timedelta(days=days))
    await safe_audit(store, user.id, "admin_purge_conversations", days=days, purged=purged)
    return {"purged": purged, "retention_days": days}
