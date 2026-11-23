from __future__ import annotations

from ragkit.core.interfaces import Guardrail
from ragkit.core.models import GuardrailResult, User
from ragkit.core.registry import register


@register("guardrail", "max_length")
class MaxLengthGuardrail(Guardrail):
    """Input size cap. Options: ``max_chars`` (default 4000), ``truncate`` (cut instead of block),
    ``message`` (refusal text)."""

    def __init__(
        self,
        max_chars: int = 4000,
        truncate: bool = False,
        message: str = "Votre question est trop longue ({max_chars} caractères maximum).",
    ):
        self.max_chars = max_chars
        self.truncate = truncate
        self.message = message

    async def check_input(self, text: str, user: User) -> GuardrailResult:
        if len(text) <= self.max_chars:
            return GuardrailResult(text=text)
        if self.truncate:
            return GuardrailResult(text=text[: self.max_chars], reasons=["truncated"])
        return GuardrailResult(
            allowed=False,
            text=self.message.format(max_chars=self.max_chars),
            reasons=["max_length"],
        )
