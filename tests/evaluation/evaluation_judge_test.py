from __future__ import annotations

from types import SimpleNamespace

import pytest

from ragkit.core.interfaces import LLM
from ragkit.core.models import LLMResult
from ragkit.evaluation.judge import LLMJudge, is_extractive, parse_judge_output, resolve_judge_llm


class ScriptedLLM(LLM):
    model_name = "scripted"

    def __init__(self, *replies: str | Exception):
        self.replies = list(replies)
        self.calls = []

    async def complete(self, messages, **kwargs):
        self.calls.append((list(messages), kwargs))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(text=reply, model="scripted")

    def stream(self, messages, **kwargs):  # pragma: no cover
        raise NotImplementedError


class ExtractiveLLM(ScriptedLLM):
    registry_name = "extractive"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"faithfulness": 0.9, "answer_relevancy": 1, "correctness": 0.5, "reasoning": "ok"}', (0.9, 1.0, 0.5)),
        ('Voici:\n```json\n{"faithfulness": 1.0, "answer_relevancy": 0.8, "correctness": 0.0,}\n```', (1.0, 0.8, 0.0)),
        ('{"faithfulness": "0,7", "answer_relevancy": "80%", "correctness": "1"}', (0.7, 0.8, 1.0)),
        ('{"faithfulness": 4, "answer_relevancy": 8, "correctness": 95}', (0.4, 0.8, 0.95)),
        ('{"faithfulness": 1.7, "answer_relevancy": -1, "correctness": 0.5}', (0.17, 0.0, 0.5)),
        ("Évaluation: faithfulness: 0.6, answer_relevancy: 0.9 correctness: 0.3", (0.6, 0.9, 0.3)),
        ('texte {"a": 1} puis {"faithfulness": 0.5, "answer_relevancy": 0.5, "correctness": 0.5}', (0.5, 0.5, 0.5)),
    ],
)
def test_parse_judge_output_is_robust(text, expected):
    scores = parse_judge_output(text)
    assert scores.error is None
    assert (scores.faithfulness, scores.answer_relevancy, scores.correctness) == pytest.approx(expected)


def test_parse_failure_reports_error():
    assert parse_judge_output("je ne sais pas").error
    assert parse_judge_output("").error
    assert parse_judge_output('{"faithfulness": null}').error


async def test_judge_uses_french_prompt_json_mode_and_expected_answer():
    llm = ScriptedLLM('{"faithfulness": 1, "answer_relevancy": 1, "correctness": 1, "reasoning": "r"}')
    scores = await LLMJudge(llm).judge("Quel plafond ?", "25 €", ["Le repas est limité à 25 €."], "25 € TTC")
    assert scores.faithfulness == 1 and scores.reasoning == "r"
    messages, kwargs = llm.calls[0]
    prompt = messages[1].content
    assert "Quel plafond ?" in prompt and "25 € TTC" in prompt and "extraits" in prompt
    assert kwargs["json_mode"] is True and kwargs["temperature"] == 0.0


async def test_judge_retries_once_then_gives_up():
    llm = ScriptedLLM("pas du json", '{"faithfulness": 0.2, "answer_relevancy": 0.2, "correctness": 0.2}')
    assert (await LLMJudge(llm).judge("q", "a", [], "")).faithfulness == 0.2
    assert len(llm.calls) == 2
    bad = ScriptedLLM("nope")
    assert (await LLMJudge(bad).judge("q", "a", [], "")).error
    boom = ScriptedLLM(RuntimeError("down"))
    assert "down" in (await LLMJudge(boom).judge("q", "a", [], "")).error


def test_resolve_judge_llm_skips_extractive_and_prefers_rewrite_llm(monkeypatch):
    monkeypatch.delenv("RAGKIT_EVAL_JUDGE_LLM", raising=False)
    real, extractive = ScriptedLLM("x"), ExtractiveLLM("x")
    settings = SimpleNamespace(evaluation=SimpleNamespace())
    services = SimpleNamespace(settings=settings, rewrite_llm=real, llm=extractive)
    assert resolve_judge_llm(services) == (real, False)
    services = SimpleNamespace(settings=settings, rewrite_llm=extractive, llm=extractive)
    assert resolve_judge_llm(services) == (None, False)
    assert is_extractive(extractive) and not is_extractive(real)
    explicit = ScriptedLLM("x")
    assert resolve_judge_llm(services, explicit) == (explicit, False)
