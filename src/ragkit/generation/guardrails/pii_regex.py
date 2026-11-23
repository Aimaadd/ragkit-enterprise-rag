from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragkit.core.interfaces import Guardrail
from ragkit.core.models import GuardrailResult, RetrievedChunk, User
from ragkit.core.registry import register

ALL_ENTITIES = ("iban", "nir", "credit_card", "email", "phone")  # also the match priority


def luhn_valid(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_valid(value: str) -> bool:
    iban = re.sub(r"\s+", "", value).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", iban):
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


def nir_valid(value: str) -> bool:
    """French social security number (13 digits + 2-digit key; Corsica 2A/2B handled)."""
    s = re.sub(r"[\s.]", "", value).upper()
    if not re.fullmatch(r"[12]\d{4}(?:\d{2}|2[AB])\d{6}\d{2}", s):
        return False
    body, key = s[:13], int(s[13:])
    body = body.replace("2A", "19").replace("2B", "18")
    return 97 - int(body) % 97 == key


_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}"),
    "phone": re.compile(
        r"(?<![\w+])(?:(?:\+|00)33[\s.\-]?(?:\(0\)[\s.\-]?)?|0)[1-9](?:[\s.\-]?\d{2}){4}(?!\d)"
    ),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"),
    "nir": re.compile(
        r"(?<![\dA-Za-z])[12][ .]?\d{2}[ .]?(?:0[1-9]|1[0-2]|[2-9]\d)[ .]?(?:\d{2}|2[AB])"
        r"[ .]?\d{3}[ .]?\d{3}[ .]?\d{2}(?!\d)"
    ),
    "credit_card": re.compile(r"(?<!\d)\d(?:[ \-]?\d){12,18}(?!\d)"),
}
_VALIDATORS = {"iban": iban_valid, "nir": nir_valid, "credit_card": luhn_valid}
_DEFAULT_LABELS = {
    "email": "[EMAIL]",
    "phone": "[TÉLÉPHONE]",
    "iban": "[IBAN]",
    "nir": "[NUMÉRO_SÉCU]",
    "credit_card": "[CARTE_BANCAIRE]",
}


@dataclass(frozen=True)
class PiiMatch:
    entity: str
    start: int
    end: int
    value: str


class PiiRedactor:
    """Finds and masks PII with validation (Luhn, IBAN mod 97, NIR key) to limit false positives."""

    def __init__(
        self, entities: Sequence[str] = ALL_ENTITIES, labels: dict[str, str] | None = None
    ):
        unknown = set(entities) - set(ALL_ENTITIES)
        if unknown:
            raise ValueError(f"Unknown PII entities {sorted(unknown)}; known: {list(ALL_ENTITIES)}")
        self.entities = [e for e in ALL_ENTITIES if e in entities]
        self.labels = {**_DEFAULT_LABELS, **(labels or {})}

    def find(self, text: str) -> list[PiiMatch]:
        accepted: list[PiiMatch] = []
        for entity in self.entities:  # priority order resolves overlaps
            validator = _VALIDATORS.get(entity)
            for m in _PATTERNS[entity].finditer(text):
                if validator and not validator(m.group(0)):
                    continue
                if any(m.start() < a.end and a.start < m.end() for a in accepted):
                    continue
                accepted.append(PiiMatch(entity, m.start(), m.end(), m.group(0)))
        return sorted(accepted, key=lambda a: a.start)

    def redact(self, text: str) -> tuple[str, list[PiiMatch]]:
        matches = self.find(text)
        for m in reversed(matches):
            text = text[: m.start] + self.labels[m.entity] + text[m.end :]
        return text, matches


@register("guardrail", "pii_regex")
class PiiRegexGuardrail(Guardrail):
    """Regex PII masking (emails, FR phones, IBAN, NIR, cards).

    Options: ``entities`` (subset of email/phone/iban/nir/credit_card), ``redact_input``
    (default false: the question is kept intact), ``redact_output`` (default true), ``labels``.
    """

    def __init__(
        self,
        entities: Sequence[str] = ALL_ENTITIES,
        redact_input: bool = False,
        redact_output: bool = True,
        labels: dict[str, str] | None = None,
    ):
        self.redactor = PiiRedactor(entities, labels)
        self.redact_input = redact_input
        self.redact_output = redact_output

    def _apply(self, text: str) -> GuardrailResult:
        redacted, matches = self.redactor.redact(text)
        return GuardrailResult(text=redacted, reasons=sorted({f"pii:{m.entity}" for m in matches}))

    async def check_input(self, text: str, user: User) -> GuardrailResult:
        return self._apply(text) if self.redact_input else GuardrailResult(text=text)

    async def check_output(self, text: str, context: Sequence[RetrievedChunk]) -> GuardrailResult:
        return self._apply(text) if self.redact_output else GuardrailResult(text=text)
