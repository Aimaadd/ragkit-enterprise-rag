"""FastAPI application factory.

Run with ``uvicorn --factory ragkit.api.app:create_app`` (or ``ragkit serve``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ragkit.api import deps
from ragkit.api.auth import OIDCValidator, validate_auth_config
from ragkit.api.errors import install_error_handlers
from ragkit.api.integrations import include_integrations
from ragkit.api.jobs import JobRegistry
from ragkit.api.middleware import RequestContextMiddleware
from ragkit.api.protocols import PipelineLike, RAGServiceLike
from ragkit.api.ratelimit import build_limiter
from ragkit.api.routes import admin, chat, conversations, documents, feedback, me, system
from ragkit.app.container import Services
from ragkit.core.config import Settings, load_settings
from ragkit.core.observability import get_logger

log = get_logger(__name__)

API_VERSION = "0.1.0"


def _try_configure_logging(settings: Settings) -> None:
    try:
        from ragkit.observability.setup import configure_logging
    except ImportError:
        return
    configure_logging(settings)


def create_app(
    settings: Settings | None = None,
    *,
    services: Services | None = None,
    rag: RAGServiceLike | None = None,
    pipeline: PipelineLike | None = None,
) -> FastAPI:
    """Build the API.

    ``services`` (and optionally ``rag`` / ``pipeline``) can be injected, e.g. in tests;
    injected services are not closed by the app. Otherwise they are built in the lifespan.
    """
    if settings is None:
        settings = services.settings if services is not None else load_settings()
    validate_auth_config(settings)
    dev_auth = settings.auth.mode == "dev"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _try_configure_logging(settings)
        if dev_auth:
            log.warning(
                "*** DEV AUTH ENABLED: identity is taken from X-Dev-User / X-Dev-Groups "
                "headers, anyone can impersonate anyone. Never use in production "
                "(set auth.mode: oidc). ***"
            )
        if app.state.services is None:
            from ragkit.app.container import build_services

            app.state.services = await build_services(settings)
            app.state.owns_services = True
        for name, state_attr, builder in (
            ("RAGService", "rag", deps.build_rag),
            ("IngestionPipeline", "pipeline", deps.build_pipeline),
        ):
            if getattr(app.state, state_attr) is None:
                try:
                    setattr(app.state, state_attr, builder(app.state.services))
                except ImportError as exc:
                    log.error("%s unavailable, related endpoints answer 503: %s", name, exc)
        try:
            yield
        finally:
            await app.state.jobs.shutdown()
            await app.state.limiter.aclose()
            if app.state.owns_services and app.state.services is not None:
                await app.state.services.aclose()

    app = FastAPI(
        title="ragkit",
        version=API_VERSION,
        description="API du RAG d'entreprise : chat sourcé, recherche, feedback, administration.",
        lifespan=lifespan,
        docs_url="/docs" if dev_auth else None,
        redoc_url=None,
        openapi_url="/openapi.json" if dev_auth else None,
    )
    app.state.settings = settings
    app.state.services = services
    app.state.owns_services = False
    app.state.rag = rag
    app.state.pipeline = pipeline
    app.state.jobs = JobRegistry()
    app.state.limiter = build_limiter(settings.api.rate_limit_per_minute)
    app.state.oidc = None if dev_auth else OIDCValidator(settings.auth)

    # Added last = outermost: CORS must answer preflights before anything else.
    app.add_middleware(RequestContextMiddleware)
    if settings.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.api.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Dev-User", "X-Dev-Groups"],
            expose_headers=["X-Request-ID", "Retry-After"],
        )
    install_error_handlers(app)

    for module in (chat, conversations, feedback, documents, me, admin):
        app.include_router(module.router, prefix="/v1")
    app.include_router(system.router)
    if settings.observability.metrics_enabled:
        app.include_router(system.metrics_router)
    if settings.api.ui_enabled:
        app.include_router(system.ui_router)
        system.mount_static(app)
    include_integrations(app)
    return app


app = create_app  # `uvicorn --factory ragkit.api.app:app` also works
