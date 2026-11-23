"""FastAPI dependencies giving routes access to the shared services (``app.state``).

Tests can inject fakes either through ``create_app(..., rag=..., pipeline=...)`` or with
``app.dependency_overrides[get_rag] = ...``.
"""

from __future__ import annotations

import importlib
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from ragkit.api.jobs import JobRegistry
from ragkit.api.protocols import PipelineLike, RAGServiceLike
from ragkit.app.container import Services
from ragkit.core.config import Settings
from ragkit.core.interfaces import MetadataStore
from ragkit.core.observability import get_logger

log = get_logger(__name__)


def _unavailable(what: str) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Service indisponible : {what}")


def build_rag(services: Services) -> RAGServiceLike:
    module = importlib.import_module("ragkit.generation.service")
    return module.RAGService(services)


def build_pipeline(services: Services) -> PipelineLike:
    module = importlib.import_module("ragkit.ingestion.pipeline")
    return module.IngestionPipeline(services)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_services(request: Request) -> Services:
    services = request.app.state.services
    if services is None:
        raise _unavailable("initialisation en cours")
    return services


def get_rag(request: Request) -> RAGServiceLike:
    state = request.app.state
    if state.rag is None:
        try:
            state.rag = build_rag(get_services(request))
        except ImportError as exc:
            log.error("RAGService unavailable: %s", exc)
            raise _unavailable("génération") from exc
    return state.rag


def get_pipeline(request: Request) -> PipelineLike:
    state = request.app.state
    if state.pipeline is None:
        try:
            state.pipeline = build_pipeline(get_services(request))
        except ImportError as exc:
            log.error("IngestionPipeline unavailable: %s", exc)
            raise _unavailable("ingestion") from exc
    return state.pipeline


def get_store(services: Annotated[Services, Depends(get_services)]) -> MetadataStore:
    return services.metadata


def get_jobs(request: Request) -> JobRegistry:
    return request.app.state.jobs


SettingsDep = Annotated[Settings, Depends(get_settings)]
ServicesDep = Annotated[Services, Depends(get_services)]
RagDep = Annotated[RAGServiceLike, Depends(get_rag)]
PipelineDep = Annotated[PipelineLike, Depends(get_pipeline)]
StoreDep = Annotated[MetadataStore, Depends(get_store)]
JobsDep = Annotated[JobRegistry, Depends(get_jobs)]
