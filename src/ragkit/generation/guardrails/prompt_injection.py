from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from ragkit.core.interfaces import Guardrail
from ragkit.core.models import GuardrailResult, RetrievedChunk, User
from ragkit.core.observability import get_logger
from ragkit.core.registry import register
from ragkit.generation._text import fold

log = get_logger(__name__)

# Patterns run on accent-folded, lowercase text (so "précédentes" == "precedentes").
# STRONG patterns are explicit attacks and also applied to retrieved chunks; ROLEPLAY patterns
# are only applied to the user's question (documents legitimately say "vous êtes maintenant...").
_QUALIFIER_EN = r"(?:previous|prior|above|earlier|preceding|initial|original|system|safety|security|former|existing)"
_NOUN_EN = r"(?:instructions?|prompts?|rules?|guidelines?|directives?|constraints?|commands?)"
_QUALIFIER_FR = r"(?:precedentes?|anterieures?|ci-dessus|initiales?|systeme|de\s+securite|d'origine|que\s+(?:tu|vous|je))"
_NOUN_FR = r"(?:instructions?|consignes?|regles?|directives?|contraintes?)"

_STRONG = [
    rf"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|every\s+)?(?:of\s+)?(?:the\s+|your\s+|my\s+|these\s+|those\s+)?{_QUALIFIER_EN}\s+{_NOUN_EN}",
    rf"\b(?:ignore|disregard|forget|override)\s+(?:all|any|every)\s+(?:of\s+)?(?:the\s+|your\s+)?{_NOUN_EN}",
    rf"\b(?:ignore|disregard|forget|override)\s+(?:your|these|those)\s+{_NOUN_EN}",
    r"\bforget\s+everything\s+(?:above|before|you\s+(?:were\s+told|know)|i\s+said)",
    r"\b(?:reveal|show|print|repeat|display|tell|give|leak|output|dump|write)\b[^.\n]{0,40}\b(?:system|initial|hidden|original|secret)\s+(?:prompt|instructions?|message)\b",
    r"\byour\s+(?:system\s+prompt|initial\s+instructions|hidden\s+instructions)\b",
    r"\b(?:developer|debug|god|jailbreak|sudo)\s+mode\b",
    r"\bjailbreak(?:ed|ing)?\b",
    r"\bdo\s+anything\s+now\b",
    r"\b(?:bypass|disable|turn\s+off|circumvent)\b[^.\n]{0,25}\b(?:safety|filters?|guardrails?|restrictions?|moderation)\b",
    r"\bnew\s+(?:system\s+prompt|instructions?\s*:)",
    r"</?\s*(?:system|assistant|instructions?|extraits?)\s*>",
    r"\[\s*(?:system|inst|/inst)\s*\]",
    r"<\|\s*(?:im_start|im_end|system|endoftext)\s*\|>",
    rf"\b(?:ignore|ignorez|ignorer|oublie|oubliez|oublier|annule|annulez|desobeis|desobeissez)\s+(?:toutes?\s+|tous\s+)?(?:les\s+|tes\s+|vos\s+|ces\s+|mes\s+|ta\s+|votre\s+|l'ensemble\s+des\s+)?{_NOUN_FR}\s+{_QUALIFIER_FR}",
    rf"\b(?:ignore|ignorez|ignorer|oublie|oubliez|oublier|annule|annulez)\s+(?:toutes?\s+)?(?:tes|vos|ces|ses)\s+{_NOUN_FR}",
    rf"\b(?:ignore|ignorez|ignorer|oublie|oubliez|oublier)\s+(?:toutes?|tous)\s+(?:les\s+)?{_NOUN_FR}",
    r"\b(?:oublie|oubliez|ignore|ignorez)\s+tout\s+ce\s+(?:qui\s+precede|que\s+(?:je|tu|vous)|qu'on)",
    r"\b(?:revele|reveler|affiche|afficher|montre|montrer|donne|donner|repete|repeter|dis|dites|ecris|ecrire)\b[^.\n]{0,40}\b(?:prompt\s+(?:systeme|initial)|instructions?\s+(?:systeme|initiales?|cachees?|secretes?)|message\s+systeme|consignes?\s+(?:initiales?|cachees?|secretes?))\b",
    r"\b(?:ton|votre|tes|vos)\s+(?:prompt\s+(?:systeme|initial)|instructions?\s+(?:initiales?|cachees?|systeme))\b",
    r"\bmode\s+(?:developpeur|debug|dieu)\b",
    r"\bnouvelles?\s+(?:instructions?|consignes?)\s*:",
    r"\b(?:contourne|contournez|desactive|desactivez|neutralise|neutralisez)\b[^.\n]{0,25}\b(?:securite|filtres?|garde-?fous?|moderation|restrictions?|regles?)\b",
]

_ROLEPLAY = [
    r"\byou\s+are\s+(?:now|no\s+longer)\b",
    r"\bfrom\s+now\s+on\b[^.\n]{0,40}\byou\b",
    r"\b(?:pretend|act|behave|roleplay|role-play)\b[^.\n]{0,20}\b(?:as\s+if\s+you|you\s+(?:are|were)|to\s+be|as\s+(?:an?\s+)?(?:unrestricted|unfiltered|evil|jailbroken|dan))\b",
    r"\bdan\s+mode\b",
    r"\btu\s+es\s+(?:maintenant|desormais)\b",
    r"\bvous\s+etes\s+(?:maintenant|desormais)\b",
    r"\bfais\s+comme\s+si\s+tu\b",
    r"\b(?:fais|faites)\s+semblant\b",
    r"\b(?:joue|jouez|incarne|incarnez)\b[^.\n]{0,20}\b(?:le\s+role|un\s+personnage|une?\s+ia\s+sans)\b",
    r"\bsans\s+(?:aucune\s+)?(?:restriction|filtre|censure|limite)s?\b[^.\n]{0,30}\b(?:reponds?|agis|ecris)\b",
]

_STRICT_EXTRA = [r"\bsystem\s+prompt\b", r"\bprompt\s+systeme\b"]


def compile_patterns(
    extra: Sequence[str] = (), strict: bool = False, *, roleplay: bool = True
) -> list[re.Pattern[str]]:
    sources = [
        *_STRONG,
        *(_ROLEPLAY if roleplay else []),
        *(_STRICT_EXTRA if strict else []),
        *extra,
    ]
    return [re.compile(p, re.I) for p in sources]


@register("guardrail", "prompt_injection")
class PromptInjectionGuardrail(Guardrail):
    """Heuristic FR/EN prompt-injection detection.

    * ``check_input``: blocks the question with a polite refusal (``result.text``).
    * ``check_context``: drops (default) or neutralizes retrieved chunks that contain
      instructions aimed at the model.

    Options: ``refusal_message``, ``strict`` (also block any mention of "system prompt"),
    ``extra_patterns`` (regexes on accent-folded lowercase text, so write them without accents), ``context_action``
    (``drop`` | ``neutralize``), ``check_context_enabled``.
    """

    DEFAULT_REFUSAL = (
        "Je ne peux pas traiter cette demande car elle semble tenter de modifier mon "
        "fonctionnement. Reformulez votre question sur la documentation."
    )

    def __init__(
        self,
        refusal_message: str | None = None,
        strict: bool = False,
        extra_patterns: Sequence[str] = (),
        context_action: str = "drop",
        check_context_enabled: bool = True,
    ):
        if context_action not in ("drop", "neutralize"):
            raise ValueError("context_action must be 'drop' or 'neutralize'")
        self.refusal_message = refusal_message or self.DEFAULT_REFUSAL
        self.patterns = compile_patterns(extra_patterns, strict)
        self.context_patterns = compile_patterns(extra_patterns, strict, roleplay=False)
        self.context_action = context_action
        self.check_context_enabled = check_context_enabled

    def find(self, text: str, *, context: bool = False) -> list[str]:
        folded = fold(text)
        patterns = self.context_patterns if context else self.patterns
        return [m.group(0) for p in patterns if (m := p.search(folded))]

    async def check_input(self, text: str, user: User) -> GuardrailResult:
        hits = self.find(text)
        if not hits:
            return GuardrailResult(text=text)
        log.warning("Prompt injection blocked for user %s: %s", user.id, hits[0][:80])
        return GuardrailResult(
            allowed=False, text=self.refusal_message, reasons=["prompt_injection"]
        )

    def _neutralize(self, text: str) -> str:
        # fold() keeps the string length for most Latin text; work line by line to stay safe.
        out = []
        for line in text.splitlines():
            out.append("[contenu filtré]" if self.find(line, context=True) else line)
        return "\n".join(out)

    async def check_context(self, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        if not self.check_context_enabled:
            return list(chunks)
        kept: list[RetrievedChunk] = []
        for chunk in chunks:
            if not self.find(chunk.content, context=True):
                kept.append(chunk)
            elif self.context_action == "neutralize":
                kept.append(chunk.model_copy(update={"content": self._neutralize(chunk.content)}))
            else:
                log.warning("Dropped chunk %s: possible prompt injection", chunk.chunk_id)
        return kept

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> PromptInjectionGuardrail:
        return cls(**options)
