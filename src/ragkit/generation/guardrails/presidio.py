from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.interfaces import Guardrail
from ragkit.core.models import GuardrailResult, RetrievedChunk, User
from ragkit.core.registry import register


@register("guardrail", "presidio")
class PresidioGuardrail(Guardrail):
    """PII masking with Microsoft Presidio (``ragkit[guardrails]``, analyzer loaded lazily).

    Options: ``language`` (needs a matching spaCy model installed), ``entities`` (Presidio
    entity names, default: all supported), ``score_threshold``, ``redact_input``,
    ``redact_output``.
    """

    def __init__(
        self,
        language: str = "en",
        entities: Sequence[str] | None = None,
        score_threshold: float = 0.5,
        redact_input: bool = False,
        redact_output: bool = True,
    ):
        self.language = language
        self.entities = list(entities) if entities else None
        self.score_threshold = score_threshold
        self.redact_input = redact_input
        self.redact_output = redact_output
        self._analyzer: Any = None

    def _load(self) -> Any:
        if self._analyzer is None:
            module = optional_import("presidio_analyzer", "guardrails")
            self._analyzer = module.AnalyzerEngine()
        return self._analyzer

    def _redact(self, text: str) -> GuardrailResult:
        results = self._load().analyze(
            text=text,
            language=self.language,
            entities=self.entities,
            score_threshold=self.score_threshold,
        )
        results = sorted(results, key=lambda r: (r.start, -(r.end - r.start)))
        kept: list[Any] = []
        for r in results:
            if not kept or r.start >= kept[-1].end:
                kept.append(r)
        for r in reversed(kept):
            text = text[: r.start] + f"<{r.entity_type}>" + text[r.end :]
        return GuardrailResult(
            text=text, reasons=sorted({f"pii:{r.entity_type.lower()}" for r in kept})
        )

    async def startup(self) -> None:
        await asyncio.to_thread(self._load)

    async def check_input(self, text: str, user: User) -> GuardrailResult:
        if not self.redact_input:
            return GuardrailResult(text=text)
        return await asyncio.to_thread(self._redact, text)

    async def check_output(self, text: str, context: Sequence[RetrievedChunk]) -> GuardrailResult:
        if not self.redact_output:
            return GuardrailResult(text=text)
        return await asyncio.to_thread(self._redact, text)
