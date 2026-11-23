"""Plugin registry.

Convention: an implementation of kind ``K`` named ``foo`` lives in module
``KIND_PACKAGES[K] + ".foo"`` (dashes become underscores) and is decorated with
``@register(K, "foo")``. Modules are imported lazily, so optional dependencies
are only needed for the components actually configured.

A fully-qualified ``"package.module:ClassName"`` type loads a custom, external plugin.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections import defaultdict
from collections.abc import Callable
from typing import Any, TypeVar

from ragkit.core.config import ComponentConfig, ConnectorConfig
from ragkit.core.errors import UnknownComponentError

KIND_PACKAGES: dict[str, str] = {
    "connector": "ragkit.connectors",
    "parser": "ragkit.ingestion.parsers",
    "chunker": "ragkit.ingestion.chunkers",
    "embedder": "ragkit.indexing.embedders",
    "vector_index": "ragkit.indexing.vector",
    "lexical_index": "ragkit.indexing.lexical",
    "metadata_store": "ragkit.storage.metadata",
    "object_store": "ragkit.storage.objects",
    "queue": "ragkit.storage.queues",
    "reranker": "ragkit.retrieval.rerankers",
    "llm": "ragkit.generation.llms",
    "guardrail": "ragkit.generation.guardrails",
    "tracer": "ragkit.observability.tracers",
}

_REGISTRY: dict[str, dict[str, type]] = defaultdict(dict)
T = TypeVar("T", bound=type)


def register(kind: str, name: str, *aliases: str) -> Callable[[T], T]:
    if kind not in KIND_PACKAGES:
        raise ValueError(f"Unknown component kind '{kind}'")

    def deco(cls: T) -> T:
        for n in (name, *aliases):
            _REGISTRY[kind][n] = cls
        cls.registry_name = name  # type: ignore[attr-defined]
        return cls

    return deco


def resolve(kind: str, type_name: str) -> type:
    if ":" in type_name:
        module_name, _, attr = type_name.partition(":")
        return getattr(importlib.import_module(module_name), attr)
    if type_name in _REGISTRY[kind]:
        return _REGISTRY[kind][type_name]
    package = KIND_PACKAGES[kind]
    module_name = f"{package}.{type_name.replace('-', '_')}"
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise UnknownComponentError(
            f"No {kind} named '{type_name}'. Available: {', '.join(available(kind))}"
        ) from exc
    if type_name not in _REGISTRY[kind]:
        raise UnknownComponentError(
            f"Module {module_name} does not register a {kind} named '{type_name}'"
        )
    return _REGISTRY[kind][type_name]


def available(kind: str) -> list[str]:
    package = importlib.import_module(KIND_PACKAGES[kind])
    names = {m.name for m in pkgutil.iter_modules(package.__path__) if not m.name.startswith("_")}
    names.update(_REGISTRY[kind])
    return sorted(names)


def create(kind: str, config: ComponentConfig) -> Any:
    cls = resolve(kind, config.type)
    return cls.from_options(dict(config.options))


def create_connector(config: ConnectorConfig) -> Any:
    cls = resolve("connector", config.type)
    return cls.from_config(config)
