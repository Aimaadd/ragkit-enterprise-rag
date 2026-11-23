"""Optional DeepEval adapter (``pip install 'ragkit[eval]'``). Imported lazily.

Scores an existing ``EvaluationReport`` with DeepEval's RAG metrics and merges the averages
into ``report.metrics`` as ``deepeval_<metric>``. DeepEval uses its own judge model
(``model`` argument or its configured default, e.g. ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.evaluation.report import EvaluationReport

DEFAULT_METRICS = ("faithfulness", "answer_relevancy", "contextual_recall")
_CLASS_NAMES = {
    "faithfulness": "FaithfulnessMetric",
    "answer_relevancy": "AnswerRelevancyMetric",
    "contextual_recall": "ContextualRecallMetric",
    "contextual_precision": "ContextualPrecisionMetric",
}


def _evaluate(report: EvaluationReport, names: tuple[str, ...], model: Any, threshold: float,
              expected: dict[str, str]) -> dict[str, float]:
    metrics_mod = optional_import("deepeval.metrics", "eval")
    case_mod = optional_import("deepeval.test_case", "eval")
    totals: dict[str, list[float]] = {n: [] for n in names}
    for item in report.items:
        if not (item.answerable and item.answered and item.answer and item.contexts):
            continue
        case = case_mod.LLMTestCase(
            input=item.question,
            actual_output=item.answer,
            expected_output=expected.get(item.id, ""),
            retrieval_context=item.contexts,
        )
        for name in names:
            kwargs: dict[str, Any] = {"threshold": threshold}
            if model is not None:
                kwargs["model"] = model
            metric = getattr(metrics_mod, _CLASS_NAMES[name])(**kwargs)
            try:
                metric.measure(case)
            except Exception:  # one failed judgement must not discard the whole run
                continue
            if metric.score is not None:
                totals[name].append(float(metric.score))
    return {f"deepeval_{n}": sum(v) / len(v) for n, v in totals.items() if v}


async def run_deepeval(
    report: EvaluationReport,
    expected_answers: dict[str, str] | None = None,
    *,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
    model: Any = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute DeepEval scores, merge them into ``report.metrics`` and return them.

    Raises ``MissingDependencyError`` when deepeval is not installed.
    """
    optional_import("deepeval", "eval")
    unknown = set(metrics) - set(_CLASS_NAMES)
    if unknown:
        raise ValueError(f"Unsupported deepeval metrics: {sorted(unknown)}")
    scores = await asyncio.to_thread(_evaluate, report, tuple(metrics), model, threshold, expected_answers or {})
    report.metrics.update(scores)
    return scores
