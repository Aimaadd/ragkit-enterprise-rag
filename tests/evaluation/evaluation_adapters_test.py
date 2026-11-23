from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest

from ragkit.core.errors import MissingDependencyError
from ragkit.evaluation.deepeval_runner import run_deepeval
from ragkit.evaluation.ragas_runner import run_ragas
from ragkit.evaluation.report import EvaluationReport, ItemResult


def _report() -> EvaluationReport:
    ok = ItemResult(id="a", question="q?", answer="r", answered=True, contexts=["ctx"])
    skipped = ItemResult(id="b", question="q2?", answered=False, answerable=False)
    return EvaluationReport(items=[ok, skipped], n_items=2)


@pytest.mark.skipif(importlib.util.find_spec("ragas") is not None, reason="ragas installed")
async def test_ragas_missing_dependency_is_explicit():
    with pytest.raises(MissingDependencyError, match="eval"):
        await run_ragas(_report())


@pytest.mark.skipif(importlib.util.find_spec("deepeval") is not None, reason="deepeval installed")
async def test_deepeval_missing_dependency_is_explicit():
    with pytest.raises(MissingDependencyError, match="eval"):
        await run_deepeval(_report())


async def test_ragas_adapter_plumbing_with_stub_module(monkeypatch):
    captured = {}

    class Frame:
        columns = ["faithfulness", "answer_relevancy"]

        def __getitem__(self, key):
            return SimpleNamespace(dropna=lambda: [0.5, 1.0]) if key == "faithfulness" else SimpleNamespace(dropna=lambda: [])

    ragas = ModuleType("ragas")
    ragas.EvaluationDataset = SimpleNamespace(from_list=lambda rows: captured.setdefault("rows", rows))
    ragas.evaluate = lambda dataset, **kw: SimpleNamespace(to_pandas=lambda: Frame())
    metrics = ModuleType("ragas.metrics")
    metrics.faithfulness = metrics.answer_relevancy = object()
    monkeypatch.setitem(sys.modules, "ragas", ragas)
    monkeypatch.setitem(sys.modules, "ragas.metrics", metrics)
    report = _report()
    scores = await run_ragas(report, {"a": "ref"}, metrics=("faithfulness", "answer_relevancy"))
    assert scores == {"ragas_faithfulness": 0.75}
    assert report.metrics["ragas_faithfulness"] == 0.75
    assert captured["rows"] == [
        {"user_input": "q?", "response": "r", "retrieved_contexts": ["ctx"], "reference": "ref"}
    ]


async def test_deepeval_adapter_plumbing_with_stub_modules(monkeypatch):
    class Case:
        def __init__(self, **kw):
            self.kw = kw

    class Metric:
        def __init__(self, threshold, model=None):
            self.score = None

        def measure(self, case):
            self.score = 0.8

    pkg = ModuleType("deepeval")
    metrics = ModuleType("deepeval.metrics")
    metrics.FaithfulnessMetric = Metric
    case_mod = ModuleType("deepeval.test_case")
    case_mod.LLMTestCase = Case
    for name, mod in {"deepeval": pkg, "deepeval.metrics": metrics, "deepeval.test_case": case_mod}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    report = _report()
    scores = await run_deepeval(report, metrics=("faithfulness",))
    assert scores == {"deepeval_faithfulness": pytest.approx(0.8)}
    with pytest.raises(ValueError):
        await run_deepeval(report, metrics=("nope",))
