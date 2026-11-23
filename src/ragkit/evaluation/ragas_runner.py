"""Optional Ragas adapter (``pip install 'ragkit[eval]'``). Imported lazily.

Scores an existing ``EvaluationReport`` (answered, answerable items with contexts) with Ragas
metrics and merges them into ``report.metrics`` as ``ragas_<metric>``. Ragas needs a judge
LLM and embeddings: pass ragas-compatible ``llm`` / ``embeddings`` wrappers, or configure
the provider through the environment variables Ragas reads (e.g. ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.evaluation.report import EvaluationReport, ItemResult

DEFAULT_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def _eligible(report: EvaluationReport) -> list[ItemResult]:
    return [i for i in report.items if i.answerable and i.answered and i.answer and i.contexts]


def _evaluate(report: EvaluationReport, metric_names: tuple[str, ...], llm: Any, embeddings: Any,
              expected: dict[str, str]) -> dict[str, float]:
    ragas = optional_import("ragas", "eval")
    ragas_metrics = optional_import("ragas.metrics", "eval")
    items = _eligible(report)
    if not items:
        return {}
    rows = [
        {
            "user_input": i.question,
            "response": i.answer,
            "retrieved_contexts": i.contexts,
            "reference": expected.get(i.id, ""),
        }
        for i in items
    ]
    dataset = ragas.EvaluationDataset.from_list(rows)
    selected = [getattr(ragas_metrics, name) for name in metric_names]
    kwargs: dict[str, Any] = {"metrics": selected}
    if llm is not None:
        kwargs["llm"] = llm
    if embeddings is not None:
        kwargs["embeddings"] = embeddings
    result = ragas.evaluate(dataset, **kwargs)
    frame = result.to_pandas()
    scores: dict[str, float] = {}
    for name in metric_names:
        if name in frame.columns:
            values = [float(v) for v in frame[name].dropna()]
            if values:
                scores[f"ragas_{name}"] = sum(values) / len(values)
    return scores


async def run_ragas(
    report: EvaluationReport,
    expected_answers: dict[str, str] | None = None,
    *,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
    llm: Any = None,
    embeddings: Any = None,
) -> dict[str, float]:
    """Compute Ragas scores, merge them into ``report.metrics`` and return them.

    ``expected_answers`` maps item id -> reference answer (needed by ``context_recall``);
    build it from the dataset: ``{i.id: i.expected_answer for i in load_dataset(path)}``.
    Raises ``MissingDependencyError`` when ragas is not installed.
    """
    optional_import("ragas", "eval")
    scores = await asyncio.to_thread(_evaluate, report, tuple(metrics), llm, embeddings, expected_answers or {})
    report.metrics.update(scores)
    return scores
