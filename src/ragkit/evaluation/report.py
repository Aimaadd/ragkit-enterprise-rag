"""Evaluation report: per-item results, aggregated metrics, thresholds and A/B comparison.

Threshold semantics (``EvaluationReport.passed`` / ``failures``):

* ``thresholds`` maps a metric name to a bound. By default a threshold is a **minimum**
  (``recall_at_k: 0.85`` -> metric must be >= 0.85).
* Metrics in ``MAX_METRICS`` (``acl_leak_rate``, ``false_refusal_rate``, ``error_rate``,
  latencies, token/cost averages) are **upper bounds** (``latency_p95_ms: 4000`` -> <= 4000).
* An explicit ``max_<metric>`` / ``min_<metric>`` prefix overrides the default direction.
* ``acl_leak_rate`` is always enforced at 0, even when not listed (principle 3 of the guide).
* A thresholded metric that was not computed (e.g. ``faithfulness`` with the extractive LLM,
  no judge) is skipped unless ``strict=True``, in which case it fails.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MAX_METRICS = frozenset(
    {
        "acl_leak_rate",
        "false_refusal_rate",
        "error_rate",
        "latency_p50_ms",
        "latency_p95_ms",
        "tokens_in_avg",
        "tokens_out_avg",
        "cost_usd_avg",
    }
)
ALWAYS_ENFORCED_MAX: dict[str, float] = {"acl_leak_rate": 0.0}
EPSILON = 1e-9
CATEGORY_COLUMNS = (  # columns of the per-category markdown table (all metrics stay in the JSON)
    "recall_at_k", "hit_rate", "mrr", "no_answer_accuracy", "citation_accuracy", "faithfulness",
    "acl_leak_rate",
)


class ItemResult(BaseModel):
    id: str
    question: str
    category: str = "general"
    difficulty: str = "medium"
    answerable: bool = True
    user_groups: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    must_not_cite: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)  # ranked, distinct
    cited_sources: list[str] = Field(default_factory=list)
    answered: bool | None = None
    answer: str | None = None
    contexts: list[str] = Field(default_factory=list)
    recall: float | None = None
    hit: float | None = None
    reciprocal_rank: float | None = None
    ndcg: float | None = None
    no_answer_correct: bool | None = None
    citation_accuracy: float | None = None
    citation_precision: float | None = None
    leaked_sources: list[str] = Field(default_factory=list)
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    correctness: float | None = None
    judge_reasoning: str | None = None
    latency_ms: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    ok: bool = False
    error: str | None = None


def threshold_spec(key: str) -> tuple[str, Literal["min", "max"]]:
    """Return ``(metric_name, direction)`` for a threshold key."""
    if key.startswith("max_"):
        return key[4:], "max"
    if key.startswith("min_"):
        return key[4:], "min"
    return key, "max" if key in MAX_METRICS else "min"


class ThresholdResult(BaseModel):
    key: str
    metric: str
    direction: Literal["min", "max"]
    bound: float
    value: float | None
    status: Literal["pass", "fail", "missing"]

    def __str__(self) -> str:
        op = ">=" if self.direction == "min" else "<="
        got = "not computed" if self.value is None else f"{self.value:.4g}"
        return f"{self.metric}: {got} (required {op} {self.bound:g}) -> {self.status.upper()}"


class MetricDelta(BaseModel):
    name: str
    previous: float | None
    current: float | None
    delta: float | None
    status: Literal["improved", "regressed", "unchanged", "new", "removed"]


class ReportDiff(BaseModel):
    """Result of ``EvaluationReport.compare``: metric deltas and per-item flips."""

    metrics: list[MetricDelta]
    regressed_items: list[str] = Field(default_factory=list)
    improved_items: list[str] = Field(default_factory=list)

    @property
    def has_regression(self) -> bool:
        return any(m.status == "regressed" for m in self.metrics) or bool(self.regressed_items)

    def to_markdown(self) -> str:
        arrows = {"improved": "▲", "regressed": "▼", "unchanged": "=", "new": "new", "removed": "gone"}
        lines = ["| Metric | Previous | Current | Δ | |", "|---|---:|---:|---:|---|"]
        for m in self.metrics:
            lines.append(
                f"| {m.name} | {_fmt(m.previous)} | {_fmt(m.current)} | "
                f"{'' if m.delta is None else f'{m.delta:+.4f}'} | {arrows[m.status]} |"
            )
        if self.regressed_items:
            lines += ["", "**Regressed items:** " + ", ".join(self.regressed_items)]
        if self.improved_items:
            lines += ["", "**Improved items:** " + ", ".join(self.improved_items)]
        return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.4g}"


class EvaluationReport(BaseModel):
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset: str = ""
    profile: str | None = None
    k: int = 5
    with_generation: bool = True
    judged: bool = False
    n_items: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    by_category: dict[str, dict[str, float]] = Field(default_factory=dict)
    items: list[ItemResult] = Field(default_factory=list)

    # ------------------------------------------------------------------ thresholds

    def check(self, thresholds: dict[str, float] | None = None, *, strict: bool = False) -> list[ThresholdResult]:
        bounds: dict[str, tuple[str, Literal["min", "max"], float]] = {}
        for key, bound in (thresholds or {}).items():
            metric, direction = threshold_spec(key)
            bounds[key] = (metric, direction, float(bound))
        for metric, bound in ALWAYS_ENFORCED_MAX.items():
            if not any(m == metric and d == "max" for m, d, _ in bounds.values()):
                bounds[f"max_{metric}"] = (metric, "max", bound)
        results: list[ThresholdResult] = []
        for key, (metric, direction, bound) in bounds.items():
            value = self.metrics.get(metric)
            if value is None:
                status: Literal["pass", "fail", "missing"] = "fail" if strict else "missing"
            elif direction == "min":
                status = "pass" if value >= bound - EPSILON else "fail"
            else:
                status = "pass" if value <= bound + EPSILON else "fail"
            results.append(
                ThresholdResult(key=key, metric=metric, direction=direction, bound=bound,
                                value=value, status=status)
            )
        return results

    def failures(self, thresholds: dict[str, float] | None = None, *, strict: bool = False) -> list[str]:
        return [str(r) for r in self.check(thresholds, strict=strict) if r.status == "fail"]

    def passed(self, thresholds: dict[str, float] | None = None, *, strict: bool = False) -> bool:
        return not self.failures(thresholds, strict=strict)

    # ------------------------------------------------------------------ comparison

    def compare(self, previous: EvaluationReport) -> ReportDiff:
        """Diff against an earlier report (A/B): metric deltas and items that flipped."""
        deltas: list[MetricDelta] = []
        for name in sorted(set(self.metrics) | set(previous.metrics)):
            cur, prev = self.metrics.get(name), previous.metrics.get(name)
            if prev is None:
                deltas.append(MetricDelta(name=name, previous=None, current=cur, delta=None, status="new"))
                continue
            if cur is None:
                deltas.append(MetricDelta(name=name, previous=prev, current=None, delta=None, status="removed"))
                continue
            delta = cur - prev
            lower_is_better = name in MAX_METRICS
            if abs(delta) < 1e-6:
                status: Literal["improved", "regressed", "unchanged"] = "unchanged"
            elif (delta < 0) == lower_is_better:
                status = "improved"
            else:
                status = "regressed"
            deltas.append(MetricDelta(name=name, previous=prev, current=cur, delta=delta, status=status))
        before = {i.id: i.ok for i in previous.items}
        regressed = [i.id for i in self.items if before.get(i.id) is True and not i.ok]
        improved = [i.id for i in self.items if before.get(i.id) is False and i.ok]
        return ReportDiff(metrics=deltas, regressed_items=regressed, improved_items=improved)

    # ------------------------------------------------------------------ rendering / io

    def to_json(self, *, indent: int | None = 2, include_contexts: bool = True) -> str:
        exclude = None if include_contexts else {"items": {"__all__": {"contexts"}}}
        return self.model_dump_json(indent=indent, exclude=exclude)

    def to_markdown(self, thresholds: dict[str, float] | None = None) -> str:
        mode = "retrieval + generation" if self.with_generation else "retrieval only (no-answer is a proxy)"
        lines = [
            "# Evaluation report",
            "",
            f"- Date: {self.created_at:%Y-%m-%d %H:%M} UTC",
            f"- Dataset: `{self.dataset}` ({self.n_items} questions)",
            f"- Mode: {mode}, k={self.k}, LLM judge: {'yes' if self.judged else 'no'}",
            "",
            "## Metrics",
            "",
        ]
        by_key = {r.metric: r for r in self.check(thresholds)}
        lines += ["| Metric | Value | Threshold | Status |", "|---|---:|---:|---|"]
        for name, value in sorted(self.metrics.items()):
            r = by_key.get(name)
            bound = "" if r is None else f"{'≥' if r.direction == 'min' else '≤'} {r.bound:g}"
            status = "" if r is None else {"pass": "✅", "fail": "❌", "missing": "–"}[r.status]
            lines.append(f"| {name} | {value:.4g} | {bound} | {status} |")
        for name, r in by_key.items():
            if name not in self.metrics:
                lines.append(f"| {name} | n/a | {'≥' if r.direction == 'min' else '≤'} {r.bound:g} | – |")
        if self.by_category:
            present = {m for v in self.by_category.values() for m in v}
            cols = [c for c in CATEGORY_COLUMNS if c in present]
            lines += ["", "## By category", "", "| Category | " + " | ".join(cols) + " |",
                      "|---|" + "---:|" * len(cols)]
            for cat, values in sorted(self.by_category.items()):
                lines.append(f"| {cat} | " + " | ".join(_fmt(values.get(c)) for c in cols) + " |")
        bad = [i for i in self.items if not i.ok]
        lines += ["", f"## Failing items ({len(bad)}/{len(self.items)})", ""]
        for item in bad:
            detail = (
                f"error: {item.error}" if item.error else
                f"expected={item.expected_sources} retrieved={item.retrieved_sources[:5]} "
                f"answered={item.answered}"
            )
            leak = f" **ACL LEAK {item.leaked_sources}**" if item.leaked_sources else ""
            lines.append(f"- `{item.id}` [{item.category}] {item.question} — {detail}{leak}")
        if not bad:
            lines.append("None 🎉")
        return "\n".join(lines) + "\n"

    def save(self, path: str | Path) -> list[Path]:
        """Write the report; ``.md`` -> markdown, anything else -> JSON. The sibling format is
        written next to it. Returns the written paths."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        json_path = p if p.suffix != ".md" else p.with_suffix(".json")
        md_path = p if p.suffix == ".md" else p.with_suffix(".md")
        json_path.write_text(self.to_json(), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return [json_path, md_path]

    @classmethod
    def load(cls, path: str | Path) -> EvaluationReport:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary(self) -> dict[str, Any]:
        return {"n_items": self.n_items, **self.metrics}
