"""Wiring: builds every configured component from Settings.

Usage::

    services = await build_services(load_settings())
    try:
        ...
    finally:
        await services.aclose()
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ragkit.core import registry
from ragkit.core.config import Settings
from ragkit.core.interfaces import (
    LLM,
    Chunker,
    Component,
    Connector,
    Embedder,
    Guardrail,
    LexicalIndex,
    MessageQueue,
    MetadataStore,
    ObjectStore,
    Parser,
    Reranker,
    Tracer,
    VectorIndex,
)
from ragkit.core.observability import get_logger

log = get_logger(__name__)


@dataclass
class Services:
    settings: Settings
    metadata: MetadataStore
    objects: ObjectStore
    queue: MessageQueue
    parser: Parser
    chunker: Chunker
    embedder: Embedder
    vector_index: VectorIndex
    lexical_index: LexicalIndex
    reranker: Reranker
    llm: LLM
    rewrite_llm: LLM
    guardrails: list[Guardrail]
    tracer: Tracer
    connectors: dict[str, Connector] = field(default_factory=dict)

    def _components(self) -> list[Component]:
        items: list[Component] = [
            self.tracer,
            self.metadata,
            self.objects,
            self.queue,
            self.parser,
            self.chunker,
            self.embedder,
            self.vector_index,
            self.lexical_index,
            self.reranker,
            self.llm,
            *self.guardrails,
            *self.connectors.values(),
        ]
        if self.rewrite_llm is not self.llm:
            items.append(self.rewrite_llm)
        return items

    async def startup(self) -> None:
        for c in self._components():
            await c.startup()
        await self.metadata.migrate()
        await self.vector_index.ensure_schema(self.embedder.dimension, self.embedder.model_name)
        await self.lexical_index.ensure_schema()

    async def aclose(self) -> None:
        for c in reversed(self._components()):
            try:
                await c.aclose()
            except Exception:  # pragma: no cover
                log.exception("Error while closing %s", type(c).__name__)

    async def health(self) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for c in self._components():
            try:
                result[type(c).__name__] = await c.healthcheck()
            except Exception:
                result[type(c).__name__] = False
        return result


def build_components(settings: Settings, with_connectors: bool = True) -> Services:
    llm = registry.create("llm", settings.llm)
    rewrite_llm = registry.create("llm", settings.rewrite_llm) if settings.rewrite_llm else llm
    connectors = {}
    if with_connectors:
        connectors = {
            c.name: registry.create_connector(c) for c in settings.connectors if c.enabled
        }
    return Services(
        settings=settings,
        metadata=registry.create("metadata_store", settings.metadata_store),
        objects=registry.create("object_store", settings.object_store),
        queue=registry.create("queue", settings.queue),
        parser=registry.create("parser", settings.parser),
        chunker=registry.create("chunker", settings.chunker),
        embedder=registry.create("embedder", settings.embedder),
        vector_index=registry.create("vector_index", settings.vector_index),
        lexical_index=registry.create("lexical_index", settings.lexical_index),
        reranker=registry.create("reranker", settings.reranker),
        llm=llm,
        rewrite_llm=rewrite_llm,
        guardrails=[registry.create("guardrail", g) for g in settings.guardrails],
        tracer=registry.create("tracer", settings.observability.tracer),
        connectors=connectors,
    )


async def build_services(settings: Settings, with_connectors: bool = True) -> Services:
    services = build_components(settings, with_connectors=with_connectors)
    await services.startup()
    return services
