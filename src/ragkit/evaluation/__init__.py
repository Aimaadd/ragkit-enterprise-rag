"""Offline evaluation: datasets, metrics, LLM judge, runner and reports (spec section 11)."""

from ragkit.evaluation.dataset import DatasetError, EvalItem, ExpectedSource, load_dataset
from ragkit.evaluation.report import EvaluationReport, ItemResult, ReportDiff
from ragkit.evaluation.runner import run_evaluation

__all__ = [
    "DatasetError",
    "EvalItem",
    "EvaluationReport",
    "ExpectedSource",
    "ItemResult",
    "ReportDiff",
    "load_dataset",
    "run_evaluation",
]
