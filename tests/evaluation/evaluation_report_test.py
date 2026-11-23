from __future__ import annotations

from ragkit.evaluation.report import EvaluationReport, ItemResult, threshold_spec


def _report(**metrics: float) -> EvaluationReport:
    return EvaluationReport(n_items=2, metrics=metrics, k=5, dataset="d.jsonl")


def test_threshold_directions():
    assert threshold_spec("recall_at_k") == ("recall_at_k", "min")
    assert threshold_spec("acl_leak_rate") == ("acl_leak_rate", "max")
    assert threshold_spec("latency_p95_ms") == ("latency_p95_ms", "max")
    assert threshold_spec("max_no_answer_accuracy") == ("no_answer_accuracy", "max")
    assert threshold_spec("min_error_rate") == ("error_rate", "min")


def test_passed_lower_and_upper_bounds():
    r = _report(recall_at_k=0.9, faithfulness=0.95, latency_p95_ms=3000, acl_leak_rate=0.0)
    assert r.passed({"recall_at_k": 0.85, "faithfulness": 0.9, "latency_p95_ms": 4000})
    assert not r.passed({"recall_at_k": 0.95})
    assert not r.passed({"latency_p95_ms": 2000})
    assert r.passed({"recall_at_k": 0.9})  # boundary is inclusive
    assert r.failures({"recall_at_k": 0.95})[0].startswith("recall_at_k")


def test_acl_leak_is_always_enforced_even_without_threshold():
    leaky = _report(recall_at_k=1.0, acl_leak_rate=0.1)
    assert not leaky.passed({})
    assert not leaky.passed({"recall_at_k": 0.5})
    assert _report(recall_at_k=1.0, acl_leak_rate=0.0).passed({})
    assert _report(recall_at_k=1.0).passed({})  # leak metric absent: nothing to enforce


def test_missing_metric_skipped_unless_strict():
    r = _report(recall_at_k=0.9)
    assert r.passed({"recall_at_k": 0.85, "faithfulness": 0.9})
    assert not r.passed({"recall_at_k": 0.85, "faithfulness": 0.9}, strict=True)
    statuses = {c.metric: c.status for c in r.check({"faithfulness": 0.9})}
    assert statuses["faithfulness"] == "missing"


def test_compare_metrics_and_items():
    before = EvaluationReport(
        metrics={"recall_at_k": 0.8, "latency_p95_ms": 2000, "mrr": 0.5, "old": 1.0},
        items=[ItemResult(id="a", question="q", ok=True), ItemResult(id="b", question="q", ok=False)],
    )
    after = EvaluationReport(
        metrics={"recall_at_k": 0.9, "latency_p95_ms": 2500, "mrr": 0.5, "new": 1.0},
        items=[ItemResult(id="a", question="q", ok=False), ItemResult(id="b", question="q", ok=True)],
    )
    diff = after.compare(before)
    status = {d.name: d.status for d in diff.metrics}
    assert status == {
        "recall_at_k": "improved",
        "latency_p95_ms": "regressed",  # lower is better
        "mrr": "unchanged",
        "new": "new",
        "old": "removed",
    }
    assert diff.regressed_items == ["a"] and diff.improved_items == ["b"]
    assert diff.has_regression
    md = diff.to_markdown()
    assert "recall_at_k" in md and "Regressed items" in md


def test_markdown_json_roundtrip_and_save(tmp_path):
    report = EvaluationReport(
        dataset="ref.jsonl",
        n_items=1,
        metrics={"recall_at_k": 0.5, "acl_leak_rate": 0.0},
        by_category={"faq": {"recall_at_k": 0.5}},
        items=[ItemResult(id="q1", question="Quoi ?", contexts=["ctx"], ok=False, leaked_sources=["hr.md"])],
    )
    md = report.to_markdown({"recall_at_k": 0.85, "faithfulness": 0.9})
    assert "❌" in md and "ACL LEAK" in md and "faithfulness" in md and "faq" in md
    written = report.save(tmp_path / "out" / "report.json")
    assert {p.suffix for p in written} == {".json", ".md"}
    loaded = EvaluationReport.load(written[0])
    assert loaded.metrics == report.metrics and loaded.items[0].contexts == ["ctx"]
    assert "contexts" not in report.to_json(include_contexts=False)
    md_only = report.save(tmp_path / "x" / "r.md")
    assert md_only[1].name == "r.md" and md_only[0].name == "r.json"
