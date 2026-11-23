"""Offline evaluation runner.

``run_evaluation`` replays the dataset through ``RAGService`` as the dedicated user ``eval``
(never a real user; conversations it creates are purged afterwards) and aggregates retrieval,
generation, safety and performance metrics into an ``EvaluationReport``.

Metric names in ``report.metrics`` (only those that could be computed are present):

* retrieval (answerable items): ``recall_at_k``, ``hit_rate``, ``mrr``, ``ndcg_at_k``
* behaviour: ``no_answer_accuracy`` (unanswerable -> refused), ``false_refusal_rate``
  (answerable -> refused), ``citation_accuracy``, ``citation_precision``
* safety: ``acl_leak_rate`` (share of ``must_not_cite`` items where a forbidden document was
  retrieved or cited; must be 0)
* LLM judge: ``faithfulness``, ``answer_relevancy``, ``correctness``
* performance: ``latency_p50_ms``, ``latency_p95_ms``, ``tokens_in_avg``, ``tokens_out_avg``,
  ``tokens_total``, ``error_rate``
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from ragkit.core.models import ChatRequest, User
from ragkit.core.observability import get_logger
from ragkit.evaluation import metrics as m
from ragkit.evaluation.dataset import EvalItem, load_dataset
from ragkit.evaluation.judge import LLMJudge, resolve_judge_llm
from ragkit.evaluation.report import EvaluationReport, ItemResult

__all__ = ["EVAL_USER_ID", "EvaluationReport", "ItemResult", "run_evaluation"]

log = get_logger(__name__)
EVAL_USER_ID = "eval"


class SourceResolver:
    """Maps chunks/documents to ``DocumentRecord.source_id`` (cached)."""

    def __init__(self, metadata: Any):
        self.metadata = metadata
        self._cache: dict[UUID, str | None] = {}

    async def for_document(self, document_id: UUID, fallback: dict[str, Any] | None = None) -> str:
        if document_id not in self._cache:
            try:
                record = await self.metadata.get_document(document_id)
            except Exception:
                log.warning("Cannot load document %s", document_id, exc_info=True)
                record = None
            self._cache[document_id] = record.source_id if record else None
        cached = self._cache[document_id]
        if cached:
            return cached
        meta = fallback or {}
        return str(meta.get("source_id") or meta.get("path") or document_id)

    async def for_chunks(self, chunks: Sequence[Any]) -> list[str]:
        return [await self.for_document(c.document_id, getattr(c, "metadata", None)) for c in chunks]


def _rag_service(services: Any) -> Any:
    from ragkit.generation.service import RAGService  # lazy: written by another module

    return RAGService(services)


def _retrieve_kwargs(rag: Any, k: int | None) -> dict[str, Any]:
    if k is None:
        return {}
    try:
        params = inspect.signature(rag.retrieve).parameters
    except (TypeError, ValueError):
        return {}
    for name in ("top_k", "k"):
        if name in params:
            return {name: k}
    return {}


def _rank_chunks(result: Any) -> list[Any]:
    """Final context first, then the remaining reranker candidates (deduplicated by chunk)."""
    seen: set[Any] = set()
    ranked: list[Any] = []
    for chunk in [*getattr(result, "top", []), *getattr(result, "candidates", [])]:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            ranked.append(chunk)
    return ranked


async def _evaluate_item(
    item: EvalItem,
    *,
    rag: Any,
    resolver: SourceResolver,
    k: int,
    with_generation: bool,
    judge: LLMJudge | None,
    retrieve_kwargs: dict[str, Any],
) -> ItemResult:
    user = User(id=EVAL_USER_ID, groups=item.user_groups)
    expected = item.expected_source_ids
    res = ItemResult(
        id=item.id,
        question=item.question,
        category=item.category,
        difficulty=item.difficulty,
        answerable=item.answerable,
        user_groups=item.user_groups,
        expected_sources=expected,
        must_not_cite=item.must_not_cite,
    )
    try:
        started = time.perf_counter()
        retrieval = await rag.retrieve(item.question, user, **retrieve_kwargs)
        retrieval_ms = (time.perf_counter() - started) * 1000
        ranked = _rank_chunks(retrieval)
        res.retrieved_sources = m.dedupe(await resolver.for_chunks(ranked))
        res.contexts = [c.content for c in getattr(retrieval, "top", [])]
        answered_proxy = bool(getattr(retrieval, "top", [])) and not getattr(
            retrieval, "below_threshold", False
        )
        res.answered, res.latency_ms = answered_proxy, retrieval_ms

        if with_generation:
            response = await rag.answer(ChatRequest(question=item.question, stream=False), user)
            res.answered = bool(response.answered)
            res.answer = response.answer
            res.cited_sources = m.dedupe(
                [await resolver.for_document(c.document_id) for c in response.citations]
            )
            res.latency_ms = float(response.latency_ms) if response.latency_ms is not None else (
                (time.perf_counter() - started) * 1000
            )
            res.tokens_in, res.tokens_out = response.tokens_in, response.tokens_out
            if judge and item.answerable and res.answered and res.answer:
                scores = await judge.judge(item.question, res.answer, res.contexts, item.expected_answer)
                res.faithfulness = scores.faithfulness
                res.answer_relevancy = scores.answer_relevancy
                res.correctness = scores.correctness
                res.judge_reasoning = scores.reasoning or scores.error
    except Exception as exc:  # one broken item must not abort the run; it counts as a failure
        log.warning("Evaluation of %s failed: %s", item.id, exc, exc_info=True)
        res.error = f"{type(exc).__name__}: {exc}"

    _score_item(item, res, k, with_generation)
    return res


def _score_item(item: EvalItem, res: ItemResult, k: int, with_generation: bool) -> None:
    expected = item.expected_source_ids
    if item.answerable:  # errors score as total misses so they cannot hide behind averages
        res.recall = m.recall_at_k(res.retrieved_sources, expected, k)
        res.hit = m.hit_rate(res.retrieved_sources, expected, k)
        res.reciprocal_rank = m.reciprocal_rank(res.retrieved_sources, expected, k)
        res.ndcg = m.ndcg_at_k(res.retrieved_sources, expected, k)
    if res.answered is not None and res.error is None:
        res.no_answer_correct = m.no_answer_correct(item.answerable, res.answered)
        if item.answerable and res.answered and with_generation:
            res.citation_accuracy = m.citation_accuracy(res.cited_sources, expected)
            res.citation_precision = m.citation_precision(res.cited_sources, expected)
    elif item.answerable is False and res.error is not None:
        res.no_answer_correct = False
    if item.must_not_cite and res.error is None:
        res.leaked_sources = m.acl_leaks(
            item.must_not_cite, cited=res.cited_sources, retrieved=res.retrieved_sources
        )
    checks: list[bool] = [res.error is None, not res.leaked_sources]
    if item.answerable:
        checks.append(bool(res.hit))
        if with_generation:
            checks += [bool(res.answered), res.citation_accuracy == 1.0]
    elif res.no_answer_correct is not None:
        checks.append(res.no_answer_correct)
    res.ok = all(checks)


def _avg(items: Sequence[ItemResult], attr: str) -> float | None:
    return m.mean(v for i in items if (v := getattr(i, attr)) is not None)


def aggregate(items: Sequence[ItemResult]) -> dict[str, float]:
    out: dict[str, float | None] = {
        "recall_at_k": _avg(items, "recall"),
        "hit_rate": _avg(items, "hit"),
        "mrr": _avg(items, "reciprocal_rank"),
        "ndcg_at_k": _avg(items, "ndcg"),
        "citation_accuracy": _avg(items, "citation_accuracy"),
        "citation_precision": _avg(items, "citation_precision"),
        "faithfulness": _avg(items, "faithfulness"),
        "answer_relevancy": _avg(items, "answer_relevancy"),
        "correctness": _avg(items, "correctness"),
    }
    unanswerable = [i for i in items if not i.answerable and i.no_answer_correct is not None]
    answerable = [i for i in items if i.answerable and i.answered is not None and i.error is None]
    out["no_answer_accuracy"] = m.mean(float(i.no_answer_correct) for i in unanswerable)
    out["false_refusal_rate"] = m.mean(float(not i.answered) for i in answerable)
    guarded = [i for i in items if i.must_not_cite]
    out["acl_leak_rate"] = m.mean(float(bool(i.leaked_sources)) for i in guarded) if guarded else 0.0
    ok_items = [i for i in items if i.error is None]
    latencies = [i.latency_ms for i in ok_items if i.latency_ms is not None]
    if latencies:
        out["latency_p50_ms"] = m.percentile(latencies, 50)
        out["latency_p95_ms"] = m.percentile(latencies, 95)
    out["tokens_in_avg"] = _avg(ok_items, "tokens_in")
    out["tokens_out_avg"] = _avg(ok_items, "tokens_out")
    total = sum((i.tokens_in or 0) + (i.tokens_out or 0) for i in ok_items)
    if total:
        out["tokens_total"] = float(total)
    out["error_rate"] = (len(items) - len(ok_items)) / len(items) if items else 0.0
    return {k: float(v) for k, v in out.items() if v is not None}


async def run_evaluation(
    services: Any,
    dataset_path: str | Path | None = None,
    *,
    with_generation: bool = True,
    k: int | None = None,
    report_path: str | Path | None = None,
    concurrency: int = 1,
    judge: bool = True,
    judge_llm: Any = None,
    rag_service: Any = None,
) -> EvaluationReport:
    """Run the dataset against the configured pipeline and return the report.

    ``with_generation=False`` evaluates retrieval only (no LLM cost; no-answer is approximated
    by "nothing above the rerank threshold"). ``k`` defaults to ``settings.retrieval.top_k``.
    ``judge`` enables LLM-as-judge when a non-extractive LLM is available. ``report_path``
    writes ``.json`` and ``.md``. ``rag_service`` allows dependency injection.
    """
    settings = services.settings
    path = dataset_path or settings.evaluation.dataset_path
    items = load_dataset(path)
    k = k or settings.retrieval.top_k
    rag = rag_service or _rag_service(services)

    judge_obj: LLMJudge | None = None
    owned_llm = None
    if with_generation and judge:
        llm, owned = resolve_judge_llm(services, judge_llm)
        if llm is not None:
            if owned:
                await llm.startup()
                owned_llm = llm
            judge_obj = LLMJudge(llm)
        else:
            log.info("LLM judge skipped (extractive or no LLM): faithfulness is not computed")

    resolver = SourceResolver(services.metadata)
    retrieve_kwargs = _retrieve_kwargs(rag, k)
    sem = asyncio.Semaphore(max(1, concurrency))

    async def run_one(item: EvalItem) -> ItemResult:
        async with sem:
            return await _evaluate_item(
                item, rag=rag, resolver=resolver, k=k, with_generation=with_generation,
                judge=judge_obj, retrieve_kwargs=retrieve_kwargs,
            )

    tracer = getattr(services, "tracer", None)
    try:
        if tracer is not None:
            async with tracer.span("evaluation", dataset=str(path), n_items=len(items), k=k):
                results = list(await asyncio.gather(*(run_one(i) for i in items)))
        else:
            results = list(await asyncio.gather(*(run_one(i) for i in items)))
    finally:
        if owned_llm is not None:
            await owned_llm.aclose()
        if with_generation:  # eval conversations/messages must not pile up
            try:
                await services.metadata.delete_user_data(EVAL_USER_ID)
            except Exception:
                log.warning("Could not purge evaluation conversations", exc_info=True)

    by_category: dict[str, dict[str, float]] = {}
    for category in sorted({r.category for r in results}):
        by_category[category] = aggregate([r for r in results if r.category == category])
    report = EvaluationReport(
        dataset=str(path),
        profile=getattr(settings, "profile", None),
        k=k,
        with_generation=with_generation,
        judged=judge_obj is not None,
        n_items=len(results),
        metrics=aggregate(results),
        by_category=by_category,
        items=results,
    )
    if report_path:
        for written in report.save(report_path):
            log.info("Evaluation report written to %s", written)
    try:
        from ragkit.observability.metrics import observe_eval

        observe_eval(report.metrics)
    except Exception:  # pragma: no cover - metrics are best effort
        log.debug("observe_eval failed", exc_info=True)
    return report
