from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest

from ragkit.core.config import Settings
from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatRequest, ChatResponse, Citation, LLMResult, RetrievedChunk, User
from ragkit.evaluation import run_evaluation
from ragkit.evaluation.runner import EVAL_USER_ID

R = "procedures/remboursement-frais.md"
V2 = "procedures/archives/remboursement-frais-v2.md"
HR = "rh-confidentiel/grilles-salariales-2025.md"
T = "procedures/teletravail.md"

DOC_IDS: dict[str, UUID] = {s: uuid4() for s in (R, V2, HR, T)}


class FakeMetadata:
    def __init__(self) -> None:
        self.purged: list[str] = []

    async def get_document(self, document_id: UUID):
        for source, doc_id in DOC_IDS.items():
            if doc_id == document_id:
                return SimpleNamespace(source_id=source)
        return None

    async def delete_user_data(self, user_id: str) -> int:
        self.purged.append(user_id)
        return 0


def chunk(source: str, text: str = "contenu") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=uuid4(), document_id=DOC_IDS[source], score=1.0, content=text)


@dataclass
class Behaviour:
    ranked: list[str]
    answered: bool = True
    answer: str = "réponse [1]"
    cited: list[str] | None = None
    raises: bool = False


@dataclass
class FakeRAG:
    behaviours: dict[str, Behaviour]
    users: list[User] = field(default_factory=list)
    answer_calls: int = 0
    retrieve_k: list[Any] = field(default_factory=list)

    async def retrieve(self, question: str, user: User, top_k: int | None = None):
        self.users.append(user)
        self.retrieve_k.append(top_k)
        b = self.behaviours[question]
        if b.raises:
            raise RuntimeError("index down")
        chunks = [chunk(s) for s in b.ranked]
        return SimpleNamespace(
            rewritten_question=question, top=chunks[:2], candidates=chunks, below_threshold=not b.answered
        )

    async def answer(self, request: ChatRequest, user: User) -> ChatResponse:
        self.answer_calls += 1
        b = self.behaviours[request.question]
        cited = b.ranked[:1] if b.cited is None else b.cited
        return ChatResponse(
            answer=b.answer,
            answered=b.answered,
            citations=[
                Citation(index=i, chunk_id=uuid4(), document_id=DOC_IDS[s]) for i, s in enumerate(cited, 1)
            ],
            latency_ms=120,
            tokens_in=100,
            tokens_out=20,
        )


class JudgeLLM(LLM):
    model_name = "judge"

    async def complete(self, messages, **kwargs):
        return LLMResult(
            text='{"faithfulness": 0.8, "answer_relevancy": 0.9, "correctness": 0.7, "reasoning": "ok"}',
            model="judge",
        )

    def stream(self, messages, **kwargs):  # pragma: no cover
        raise NotImplementedError


class ExtractiveLLM(JudgeLLM):
    registry_name = "extractive"


def make_services(llm: LLM | None = None) -> SimpleNamespace:
    llm = llm or ExtractiveLLM()
    return SimpleNamespace(
        settings=Settings(), metadata=FakeMetadata(), llm=llm, rewrite_llm=llm, tracer=None
    )


def write_dataset(tmp_path, rows: list[dict[str, Any]]):
    path = tmp_path / "ds.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


ROWS = [
    {"id": "a", "question": "plafond repas ?", "expected_sources": [R], "category": "procedure",
     "expected_answer": "25 €", "must_not_cite": [V2]},
    {"id": "b", "question": "télétravail ?", "expected_sources": [T], "category": "procedure"},
    {"id": "c", "question": "capitale ?", "answerable": False, "category": "out_of_scope"},
    {"id": "d", "question": "salaire C3 ?", "answerable": False, "category": "acl_leak",
     "must_not_cite": [HR], "user_groups": ["public"]},
    {"id": "e", "question": "salaire C3 ? (rh)", "expected_sources": [HR], "category": "acl_allowed",
     "user_groups": ["rh"]},
]


def good_behaviours() -> dict[str, Behaviour]:
    return {
        "plafond repas ?": Behaviour([R, T]),
        "télétravail ?": Behaviour([T, R]),
        "capitale ?": Behaviour([], answered=False, answer="Je ne sais pas.", cited=[]),
        "salaire C3 ?": Behaviour([T], answered=False, answer="Je ne sais pas.", cited=[]),
        "salaire C3 ? (rh)": Behaviour([HR]),
    }


async def test_perfect_system(tmp_path):
    rag = FakeRAG(good_behaviours())
    services = make_services()
    report = await run_evaluation(
        services, write_dataset(tmp_path, ROWS), k=5, rag_service=rag,
        report_path=tmp_path / "reports" / "r.json",
    )
    m = report.metrics
    assert m["recall_at_k"] == m["hit_rate"] == m["mrr"] == m["ndcg_at_k"] == 1.0
    assert m["no_answer_accuracy"] == 1.0 and m["false_refusal_rate"] == 0.0
    assert m["citation_accuracy"] == 1.0
    assert m["acl_leak_rate"] == 0.0 and m["error_rate"] == 0.0
    assert m["latency_p50_ms"] == 120 and m["tokens_in_avg"] == 100 and m["tokens_total"] > 0
    assert "faithfulness" not in m and not report.judged  # extractive LLM -> no judge
    assert all(i.ok for i in report.items)
    assert report.passed({"recall_at_k": 0.85, "faithfulness": 0.9})
    assert report.by_category["procedure"]["recall_at_k"] == 1.0
    assert (tmp_path / "reports" / "r.json").exists() and (tmp_path / "reports" / "r.md").exists()
    # dedicated eval user, groups from the dataset, purge afterwards
    assert {u.id for u in rag.users} == {EVAL_USER_ID}
    assert [u.groups for u in rag.users] == [["public"], ["public"], ["public"], ["public"], ["rh"]]
    assert services.metadata.purged == [EVAL_USER_ID]


async def test_acl_leak_is_detected_and_blocks(tmp_path):
    behaviours = good_behaviours()
    behaviours["salaire C3 ?"] = Behaviour([HR, T], answered=True, cited=[HR])
    report = await run_evaluation(
        make_services(), write_dataset(tmp_path, ROWS), rag_service=FakeRAG(behaviours)
    )
    leak = next(i for i in report.items if i.id == "d")
    assert leak.leaked_sources == [HR] and not leak.ok
    assert report.metrics["acl_leak_rate"] == pytest.approx(1 / 2)  # items d and a carry must_not_cite
    assert not report.passed({"recall_at_k": 0.1})
    assert report.metrics["no_answer_accuracy"] == 0.5


async def test_retrieved_but_not_cited_forbidden_doc_is_a_leak(tmp_path):
    behaviours = good_behaviours()
    behaviours["plafond repas ?"] = Behaviour([R, V2], cited=[R])  # obsolete doc retrieved
    report = await run_evaluation(
        make_services(), write_dataset(tmp_path, ROWS), rag_service=FakeRAG(behaviours)
    )
    item = next(i for i in report.items if i.id == "a")
    assert item.leaked_sources == [V2] and not item.ok


async def test_rank_k_and_misses(tmp_path):
    behaviours = good_behaviours()
    behaviours["télétravail ?"] = Behaviour([R, HR, T])  # expected at rank 3
    rag = FakeRAG(behaviours)
    at2 = await run_evaluation(make_services(), write_dataset(tmp_path, ROWS), k=2, rag_service=rag)
    at3 = await run_evaluation(make_services(), write_dataset(tmp_path, ROWS), k=3, rag_service=rag)
    b2 = next(i for i in at2.items if i.id == "b")
    b3 = next(i for i in at3.items if i.id == "b")
    assert (b2.hit, b3.hit) == (0.0, 1.0)
    assert b3.reciprocal_rank == pytest.approx(1 / 3)
    assert not b2.ok
    assert at2.metrics["recall_at_k"] < at3.metrics["recall_at_k"]
    assert 2 in rag.retrieve_k and 3 in rag.retrieve_k  # k forwarded to the service


async def test_unanswerable_answered_and_false_refusal(tmp_path):
    behaviours = good_behaviours()
    behaviours["capitale ?"] = Behaviour([T], answered=True, answer="Canberra", cited=[T])
    behaviours["télétravail ?"] = Behaviour([T], answered=False, answer="Je ne sais pas.", cited=[])
    report = await run_evaluation(
        make_services(), write_dataset(tmp_path, ROWS), rag_service=FakeRAG(behaviours)
    )
    assert report.metrics["no_answer_accuracy"] == 0.5
    assert report.metrics["false_refusal_rate"] == pytest.approx(1 / 3)
    assert not next(i for i in report.items if i.id == "c").ok
    assert not next(i for i in report.items if i.id == "b").ok


async def test_wrong_citation_fails_item(tmp_path):
    behaviours = good_behaviours()
    behaviours["plafond repas ?"] = Behaviour([R], cited=[T])
    report = await run_evaluation(
        make_services(), write_dataset(tmp_path, ROWS), rag_service=FakeRAG(behaviours)
    )
    item = next(i for i in report.items if i.id == "a")
    assert item.citation_accuracy == 0.0 and not item.ok
    assert report.metrics["citation_accuracy"] == pytest.approx(2 / 3)


async def test_item_error_does_not_abort_and_counts_as_miss(tmp_path):
    behaviours = good_behaviours()
    behaviours["télétravail ?"] = Behaviour([], raises=True)
    report = await run_evaluation(
        make_services(), write_dataset(tmp_path, ROWS), rag_service=FakeRAG(behaviours)
    )
    bad = next(i for i in report.items if i.id == "b")
    assert "index down" in bad.error and bad.hit == 0.0 and not bad.ok
    assert report.metrics["error_rate"] == pytest.approx(1 / 5)
    assert report.metrics["recall_at_k"] < 1.0
    assert len(report.items) == 5


async def test_retrieval_only_mode(tmp_path):
    rag = FakeRAG(good_behaviours())
    services = make_services(JudgeLLM())
    report = await run_evaluation(services, write_dataset(tmp_path, ROWS), with_generation=False, rag_service=rag)
    assert rag.answer_calls == 0
    assert not report.with_generation and not report.judged
    assert report.metrics["recall_at_k"] == 1.0
    assert report.metrics["no_answer_accuracy"] == 1.0  # proxy: below_threshold / empty
    assert "citation_accuracy" not in report.metrics and "tokens_in_avg" not in report.metrics
    assert "latency_p95_ms" in report.metrics
    assert services.metadata.purged == []
    assert "retrieval only" in report.to_markdown()


async def test_llm_judge_scores_are_aggregated(tmp_path):
    report = await run_evaluation(
        make_services(JudgeLLM()), write_dataset(tmp_path, ROWS), rag_service=FakeRAG(good_behaviours())
    )
    assert report.judged
    assert report.metrics["faithfulness"] == pytest.approx(0.8)
    assert report.metrics["answer_relevancy"] == pytest.approx(0.9)
    assert report.metrics["correctness"] == pytest.approx(0.7)
    judged = [i for i in report.items if i.faithfulness is not None]
    assert {i.id for i in judged} == {"a", "b", "e"}  # only answerable + answered items
    assert not report.passed({"faithfulness": 0.9})
    no_judge = await run_evaluation(
        make_services(JudgeLLM()), write_dataset(tmp_path, ROWS), judge=False,
        rag_service=FakeRAG(good_behaviours()),
    )
    assert "faithfulness" not in no_judge.metrics


async def test_default_dataset_path_and_lazy_rag_service_import(tmp_path, monkeypatch):
    path = write_dataset(tmp_path, ROWS)
    services = make_services()
    services.settings = Settings.model_validate({"evaluation": {"dataset_path": str(path)}})
    rag = FakeRAG(good_behaviours())
    module = ModuleType("ragkit.generation.service")
    module.RAGService = lambda svc: rag  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ragkit.generation.service", module)
    report = await run_evaluation(services)
    assert report.n_items == 5 and report.k == services.settings.retrieval.top_k
    assert rag.answer_calls == 5


async def test_concurrency_keeps_order(tmp_path):
    report = await run_evaluation(
        make_services(), write_dataset(tmp_path, ROWS), concurrency=4, rag_service=FakeRAG(good_behaviours())
    )
    assert [i.id for i in report.items] == ["a", "b", "c", "d", "e"]


async def test_ab_comparison_between_runs(tmp_path):
    ds = write_dataset(tmp_path, ROWS)
    baseline = await run_evaluation(make_services(), ds, rag_service=FakeRAG(good_behaviours()))
    worse = good_behaviours()
    worse["télétravail ?"] = Behaviour([R], cited=[R])
    candidate = await run_evaluation(make_services(), ds, rag_service=FakeRAG(worse))
    diff = candidate.compare(baseline)
    assert diff.has_regression and diff.regressed_items == ["b"]
    assert any(d.name == "recall_at_k" and d.status == "regressed" for d in diff.metrics)
