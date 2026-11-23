"""LLM-as-judge: faithfulness, answer relevancy and correctness on a 0-1 scale.

The judge LLM is, in order: an explicit ``llm`` argument, ``settings.evaluation.judge_llm`` or
the ``RAGKIT_EVAL_JUDGE_LLM`` env var (JSON ``{"type": ..., "options": {...}}``), then
``services.rewrite_llm``. Judging is skipped when the resolved LLM is the ``extractive``
fallback (it cannot grade anything). Calibrate the judge against human labels before using
its scores as blocking CI thresholds (see docs/evaluation.md).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from ragkit.core.config import ComponentConfig
from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatMessage
from ragkit.core.observability import get_logger

log = get_logger(__name__)

JUDGE_ENV = "RAGKIT_EVAL_JUDGE_LLM"
MAX_CONTEXT_CHARS = 12_000

SYSTEM_PROMPT = (
    "Tu es un évaluateur rigoureux de systèmes de questions-réponses documentaires. "
    "Tu notes une réponse selon trois critères, chacun entre 0.0 et 1.0, et tu réponds "
    "uniquement avec un objet JSON."
)

USER_TEMPLATE = """Question de l'utilisateur :
{question}

Extraits fournis au système (seule source autorisée) :
{context}

Réponse du système :
{answer}

Réponse de référence (vérité terrain) :
{expected}

Critères :
- faithfulness : toutes les affirmations de la réponse sont-elles soutenues par les extraits ? \
1.0 = totalement fidèle, 0.0 = inventée ou contredite par les extraits.
- answer_relevancy : la réponse répond-elle directement à la question posée ? \
1.0 = pertinente et complète, 0.0 = hors sujet.
- correctness : la réponse est-elle équivalente à la réponse de référence (mêmes faits, \
mêmes chiffres) ? 1.0 = équivalente, 0.5 = partiellement correcte, 0.0 = fausse ou contradictoire.

Réponds uniquement avec ce JSON, sans texte autour :
{{"faithfulness": <0-1>, "answer_relevancy": <0-1>, "correctness": <0-1>, "reasoning": "<une phrase>"}}"""

SCORE_KEYS = ("faithfulness", "answer_relevancy", "correctness")


class JudgeScores(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    correctness: float | None = None
    reasoning: str | None = None
    error: str | None = None


def is_extractive(llm: Any) -> bool:
    name = getattr(llm, "registry_name", "") or type(llm).__name__
    return "extractive" in name.lower()


def _normalise_score(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip().replace(",", ".").rstrip("%")
        try:
            number = float(text)
        except ValueError:
            return None
        if value.strip().endswith("%"):
            number /= 100
    elif isinstance(value, int | float):
        number = float(value)
    else:
        return None
    if number != number:  # NaN
        return None
    if number > 1:  # tolerate 0-5, 0-10 or 0-100 scales
        number = number / 10 if number <= 10 else number / 100
    return min(max(number, 0.0), 1.0)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _candidate_objects(text: str) -> list[str]:
    candidates = [m.group(1) for m in _FENCE.finditer(text)]
    depth, start = 0, None
    for i, ch in enumerate(text):  # balanced top-level {...} blocks
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : i + 1])
    return [*candidates, text]


def parse_judge_output(text: str) -> JudgeScores:
    """Extract scores from messy LLM output (fences, prose, trailing commas, '0,8', 8/10...)."""
    for candidate in _candidate_objects(text or ""):
        cleaned = _TRAILING_COMMA.sub(r"\1", candidate.strip())
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        scores = {key: _normalise_score(data.get(key)) for key in SCORE_KEYS}
        if any(v is not None for v in scores.values()):
            reasoning = data.get("reasoning")
            return JudgeScores(**scores, reasoning=str(reasoning) if reasoning else None)
    # last resort: key: number pairs in free text
    found = {
        key: _normalise_score(m.group(1))
        for key in SCORE_KEYS
        if (m := re.search(rf"{key}\W+(\d+(?:[.,]\d+)?)", text or "", re.IGNORECASE))
    }
    if found:
        return JudgeScores(**found)
    return JudgeScores(error="unparseable judge output")


def _format_context(contexts: list[str]) -> str:
    out: list[str] = []
    used = 0
    for i, text in enumerate(contexts, 1):
        remaining = MAX_CONTEXT_CHARS - used
        if remaining <= 0:
            break
        snippet = text[:remaining]
        out.append(f"[{i}] {snippet}")
        used += len(snippet)
    return "\n\n".join(out) or "(aucun extrait)"


@dataclass
class LLMJudge:
    llm: LLM
    model: str | None = None
    retries: int = 1

    async def judge(
        self, question: str, answer: str, contexts: list[str], expected_answer: str
    ) -> JudgeScores:
        prompt = USER_TEMPLATE.format(
            question=question,
            context=_format_context(contexts),
            answer=answer,
            expected=expected_answer or "(non fournie)",
        )
        messages = [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=prompt),
        ]
        last_error = "no attempt"
        for _ in range(self.retries + 1):
            try:
                result = await self.llm.complete(
                    messages, temperature=0.0, max_tokens=400, model=self.model, json_mode=True
                )
            except Exception as exc:  # judge failures must not abort an evaluation run
                last_error = f"{type(exc).__name__}: {exc}"
                log.warning("Judge call failed: %s", last_error)
                continue
            scores = parse_judge_output(result.text)
            if scores.error is None:
                return scores
            last_error = scores.error
            messages = [*messages, ChatMessage(role="assistant", content=result.text),
                        ChatMessage(role="user", content="Réponds uniquement avec le JSON demandé.")]
        return JudgeScores(error=last_error)


def resolve_judge_llm(services: Any, llm: LLM | None = None) -> tuple[LLM | None, bool]:
    """Pick the judge LLM. Returns ``(llm, owned)``; ``llm`` is ``None`` when judging should be
    skipped, ``owned`` tells the caller it must ``startup()``/``aclose()`` the instance."""
    owned = False
    if llm is None:
        config = getattr(getattr(services.settings, "evaluation", None), "judge_llm", None)
        raw = os.environ.get(JUDGE_ENV, "").strip()
        if config is None and raw:
            config = ComponentConfig.model_validate(json.loads(raw))
        if config is not None:
            from ragkit.core import registry

            llm, owned = registry.create("llm", config), True
        else:
            llm = getattr(services, "rewrite_llm", None) or getattr(services, "llm", None)
    if llm is None or is_extractive(llm):
        return None, False
    return llm, owned
