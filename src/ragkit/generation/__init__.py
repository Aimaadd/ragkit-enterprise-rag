"""Generation: prompts, LLM gateway, guardrails, citations and the RAG service."""

from __future__ import annotations

from typing import Any

__all__ = ["RAGService"]


def __getattr__(name: str) -> Any:  # lazy: `import ragkit.generation` stays cheap
    if name == "RAGService":
        from ragkit.generation.service import RAGService

        return RAGService
    raise AttributeError(name)
