from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from typing import Any

from ragkit.core.config import ComponentConfig
from ragkit.core.interfaces import LLM, Guardrail
from ragkit.core.models import ChatMessage, GuardrailResult, User
from ragkit.core.observability import get_logger
from ragkit.core.registry import create, register
from ragkit.generation._text import fold, tokens

log = get_logger(__name__)


@register("guardrail", "scope")
class ScopeGuardrail(Guardrail):
    """Out-of-scope refusal by keywords and/or an LLM classifier.

    Options:
      * ``blocked_topics``: keywords/phrases; any match refuses.
      * ``allowed_topics``: keywords; if set and none matches, the question is out of scope
        (decided by the LLM when ``use_llm`` is on, otherwise refused). Questions shorter than
        ``min_words`` (likely follow-ups) skip the allow-list check.
      * ``use_llm`` / ``classifier`` ({type, options}): LLM yes/no scope classifier; defaults to
        the platform's rewrite LLM. Classifier failures follow ``fail_open`` (default true).
      * ``refusal_message``.
    """

    def __init__(
        self,
        allowed_topics: Sequence[str] = (),
        blocked_topics: Sequence[str] = (),
        use_llm: bool = False,
        classifier: dict[str, Any] | LLM | None = None,
        refusal_message: str = (
            "Cette question sort du périmètre de cet assistant. "
            "Posez-moi une question sur la documentation de l'entreprise."
        ),
        min_words: int = 3,
        fail_open: bool = True,
        timeout: float = 15.0,
    ):
        self.allowed = [fold(t) for t in allowed_topics]
        self.blocked = [fold(t) for t in blocked_topics]
        self.use_llm = use_llm or classifier is not None
        self.llm: LLM | None = (
            create("llm", ComponentConfig(**classifier))
            if isinstance(classifier, dict)
            else classifier
        )
        self.allowed_labels = list(allowed_topics)
        self.refusal_message = refusal_message
        self.min_words = min_words
        self.fail_open = fail_open
        self.timeout = timeout

    def bind_services(self, services: Any) -> None:
        if self.use_llm and self.llm is None:
            self.llm = services.rewrite_llm

    @staticmethod
    def _match(folded: str, keywords: list[str]) -> bool:
        return any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", folded) for k in keywords if k)

    async def _classify(self, text: str) -> bool:
        assert self.llm is not None
        topics = ", ".join(self.allowed_labels) or "documentation d'entreprise"
        system = (
            "Tu classes des questions. Le périmètre autorisé est : " + topics + ". "
            "La question suivante est-elle dans le périmètre (ou une relance de conversation "
            'plausible) ? Réponds uniquement en JSON : {"in_scope": true|false}.'
        )
        result = await asyncio.wait_for(
            self.llm.complete(
                [
                    ChatMessage(role="system", content=system),
                    ChatMessage(role="user", content=text),
                ],
                temperature=0.0,
                max_tokens=30,
                json_mode=True,
            ),
            self.timeout,
        )
        match = re.search(r"\{.*\}", result.text, re.S)
        return bool(json.loads(match.group(0)).get("in_scope", True)) if match else True

    async def check_input(self, text: str, user: User) -> GuardrailResult:
        folded = fold(text)
        if self.blocked and self._match(folded, self.blocked):
            return GuardrailResult(
                allowed=False, text=self.refusal_message, reasons=["out_of_scope"]
            )
        if (
            not self.allowed
            or self._match(folded, self.allowed)
            or len(tokens(folded)) < self.min_words
        ):
            return GuardrailResult(text=text)
        if self.use_llm and self.llm is not None:
            try:
                in_scope = await self._classify(text)
            except Exception as exc:
                log.warning("Scope classifier failed: %s", exc)
                in_scope = self.fail_open
            if in_scope:
                return GuardrailResult(text=text)
        return GuardrailResult(allowed=False, text=self.refusal_message, reasons=["out_of_scope"])
