from uuid import uuid4

import pytest

from ragkit.core.config import RetrievalConfig, Settings
from ragkit.core.interfaces import Guardrail, Reranker
from ragkit.core.models import ChatMessage, DocumentStatus, RetrievedChunk, User
from ragkit.retrieval.hybrid import HybridRetriever
from ragkit.retrieval.testing import FakeLLM, add_document, make_services

ALICE = User(id="alice", groups=["hr"])
BOB = User(id="bob", groups=["finance"])


def settings(**retrieval) -> Settings:
    return Settings(
        retrieval=RetrievalConfig(min_rerank_score=None, query_rewrite=False, **retrieval)
    )


class ReverseReranker(Reranker):
    """Scores by reverse fused order so we can check that its output is used."""

    def __init__(self, scores: list[float]):
        self.scores = scores

    async def rerank(self, query, candidates, top_k):
        out = [
            c.model_copy(update={"rerank_score": s, "score": s})
            for c, s in zip(candidates, self.scores, strict=False)
        ]
        return sorted(out, key=lambda c: -c.rerank_score)[:top_k]


async def corpus(services):
    await add_document(
        services, "Congés", ["Les congés payés sont de 25 jours par an."], acl=["hr"]
    )
    await add_document(
        services,
        "Notes de frais",
        ["Les notes de frais sont remboursées sous 30 jours."],
        acl=["finance"],
    )
    await add_document(
        services, "Charte", ["La charte interne décrit les congés exceptionnels."], acl=["public"]
    )


async def test_acl_filters_are_passed_to_both_indexes():
    services = make_services(settings())
    await corpus(services)
    await HybridRetriever(services).search(
        "congés payés", ALICE, source_systems=["fs"], metadata_filters={"team": "x"}
    )

    vec = services.vector_index.calls[0]
    lex_query, lex = services.lexical_index.calls[0]
    for f in (vec, lex):
        assert set(f.principals) == {"hr", "public", "user:alice"}
        assert f.statuses == [DocumentStatus.ACTIVE]
        assert f.valid_at is not None
        assert f.source_systems == ["fs"]
        assert f.metadata == {"team": "x"}
    assert lex_query == "congés payés"


async def test_unauthorized_documents_never_come_back():
    services = make_services(settings())
    await corpus(services)
    result = await HybridRetriever(services).search("notes de frais remboursées", ALICE)
    assert all(c.title != "Notes de frais" for c in result.candidates)
    result = await HybridRetriever(services).search("notes de frais remboursées", BOB)
    assert result.top[0].title == "Notes de frais"


async def test_obsolete_documents_excluded_by_default():
    services = make_services(settings())
    await add_document(
        services,
        "Ancienne procédure",
        ["procédure de remboursement"],
        status=DocumentStatus.OBSOLETE,
    )
    result = await HybridRetriever(services).search("procédure de remboursement", ALICE)
    assert result.top == []


async def test_candidates_carry_ranks_and_fused_score():
    services = make_services(settings())
    await corpus(services)
    result = await HybridRetriever(services).search("congés payés", ALICE)
    best = result.top[0]
    assert best.title == "Congés"
    assert best.dense_rank == 1 and best.lexical_rank == 1
    assert best.fused_score == pytest.approx(2 / 61)
    assert best.rerank_score is None  # reranker `none`
    assert result.candidates[0].chunk_id == best.chunk_id


async def test_question_hits_map_to_parent_chunk_with_hit_doc_info():
    services = make_services(settings())
    doc, chunks = await add_document(
        services,
        "Guide télétravail",
        ["Le forfait mensuel est versé le 5 du mois.", "Le matériel est fourni par la DSI."],
        url="http://wiki/teletravail",
        version="3",
        questions={0: ["Quand reçoit-on l'indemnité de remote ?"]},
    )
    result = await HybridRetriever(services).search("indemnité remote", ALICE)
    assert len(result.top) == 1  # question collapsed into its parent
    top = result.top[0]
    assert top.chunk_id == chunks[0].id
    assert top.kind == "chunk" and top.parent_id is None
    assert top.content == chunks[0].content  # parent's text, not the question's
    assert (top.title, top.url, top.version) == (
        "Guide télétravail",
        "http://wiki/teletravail",
        "3",
    )
    assert top.document_id == doc.id


async def test_question_and_parent_hits_collapse_into_one_candidate():
    services = make_services(settings())
    _, chunks = await add_document(
        services,
        "FAQ",
        ["Le badge est remis à l'accueil.", "Le parking est gratuit."],
        questions={0: ["Où récupérer mon badge ?"]},
    )
    result = await HybridRetriever(services).search("badge accueil", ALICE)
    assert [c.chunk_id for c in result.top] == [chunks[0].id]
    assert len(result.candidates) == 1  # no duplicate for the question entry
    assert result.top[0].fused_score == pytest.approx(2 / 61)  # counted once per list (best rank)


async def test_orphan_question_hit_is_dropped():
    services = make_services(settings())
    _, chunks = await add_document(services, "FAQ", ["Texte"], questions={0: ["badge accueil ?"]})
    services.metadata.chunks.pop(chunks[0].id)  # parent vanished from the metadata store
    result = await HybridRetriever(services).search("badge accueil", ALICE)
    assert result.top == []


async def test_threshold_sets_below_threshold():
    services = make_services(
        Settings(retrieval=RetrievalConfig(min_rerank_score=0.5, query_rewrite=False)),
        reranker=ReverseReranker([0.2, 0.1, 0.05]),
    )
    await corpus(services)
    result = await HybridRetriever(services).search("congés", ALICE)
    assert result.top and result.below_threshold is True
    assert result.best_score == pytest.approx(0.2)

    services.reranker = ReverseReranker([0.9, 0.1])
    result = await HybridRetriever(services).search("congés", ALICE)
    assert result.below_threshold is False


async def test_threshold_ignored_without_reranker():
    services = make_services(
        Settings(retrieval=RetrievalConfig(min_rerank_score=0.9, query_rewrite=False))
    )
    await corpus(services)
    result = await HybridRetriever(services).search("congés", ALICE)
    assert result.top and not result.below_threshold


async def test_reranker_failure_falls_back_to_fused_order():
    class Boom(Reranker):
        async def rerank(self, query, candidates, top_k):
            raise RuntimeError("down")

    services = make_services(
        Settings(retrieval=RetrievalConfig(min_rerank_score=0.9, query_rewrite=False)),
        reranker=Boom(),
    )
    await corpus(services)
    result = await HybridRetriever(services).search("congés", ALICE)
    assert result.top and all(c.rerank_score is None for c in result.top)
    assert not result.below_threshold


async def test_top_k_and_candidates_limits():
    services = make_services(settings(top_k=2, candidates=3))
    for i in range(6):
        await add_document(services, f"Doc{i}", [f"politique voyage numéro {i}"])
    result = await HybridRetriever(services).search("politique voyage", ALICE)
    assert len(result.candidates) == 3
    assert len(result.top) == 2


async def test_rewrite_uses_history_and_feeds_the_searches():
    llm = FakeLLM(["Combien de jours de congés payés pour les CDD ?"])
    services = make_services(
        Settings(retrieval=RetrievalConfig(min_rerank_score=None, query_rewrite=True)),
        rewrite_llm=llm,
    )
    await corpus(services)
    history = [
        ChatMessage(role="user", content="Parle-moi des congés"),
        ChatMessage(role="assistant", content="25 jours [1]"),
    ]
    result = await HybridRetriever(services).search("et pour les CDD ?", ALICE, history=history)
    assert result.rewritten_question == "Combien de jours de congés payés pour les CDD ?"
    assert services.lexical_index.calls[0][0] == result.rewritten_question
    system = llm.calls[0][0].content
    assert "autonome" in system
    assert "[1]" not in llm.calls[0][1].content  # old citation markers stripped from history


async def test_rewrite_skipped_without_history_and_falls_back_on_error():
    llm = FakeLLM(["jamais utilisé"])
    services = make_services(
        Settings(retrieval=RetrievalConfig(query_rewrite=True)), rewrite_llm=llm
    )
    await corpus(services)
    result = await HybridRetriever(services).search("congés payés", ALICE)
    assert llm.calls == [] and result.rewritten_question == "congés payés"

    llm = FakeLLM(error=RuntimeError("timeout"))
    services.rewrite_llm = llm
    history = [ChatMessage(role="user", content="a"), ChatMessage(role="assistant", content="b")]
    result = await HybridRetriever(services).search("congés payés", ALICE, history=history)
    assert result.rewritten_question == "congés payés"


async def test_multi_query_and_hyde():
    llm = FakeLLM(
        lambda msgs: (
            "vacances annuelles\n- jours de repos"
            if "reformulations" in msgs[0].content
            else "Les salariés ont 25 jours de congés payés."
        )
    )
    services = make_services(
        Settings(
            retrieval=RetrievalConfig(
                min_rerank_score=None, query_rewrite=False, multi_query=2, hyde=True
            )
        ),
        rewrite_llm=llm,
    )
    await corpus(services)
    result = await HybridRetriever(services).search("congés", ALICE)
    assert result.queries == ["congés", "vacances annuelles", "jours de repos"]
    assert len(services.vector_index.calls) == 4  # 3 queries + HyDE passage (dense only)
    assert len(services.lexical_index.calls) == 3
    assert result.top[0].title == "Congés"


async def test_parent_document_expansion_after_rerank():
    services = make_services(settings(parent_document=True, top_k=1))
    _, chunks = await add_document(
        services,
        "Procédure",
        [
            "Introduction générale.",
            "Le remboursement des frais exige un justificatif.",
            "Conclusion et contacts.",
        ],
        section_path="Frais",
    )
    result = await HybridRetriever(services).search("remboursement justificatif", ALICE)
    assert len(result.top) == 1
    assert result.top[0].chunk_id == chunks[1].id
    for c in chunks:
        assert c.content in result.top[0].content


async def test_check_context_guardrail_applied_to_final_chunks():
    class DropAll(Guardrail):
        async def check_context(self, chunks):
            return []

    services = make_services(settings(), guardrails=[DropAll()])
    await corpus(services)
    result = await HybridRetriever(services).search("congés", ALICE)
    assert result.top == [] and result.candidates


async def test_document_date_and_info_filled_from_metadata():
    services = make_services(settings())
    await add_document(services, "Congés", ["congés payés"], url="http://x")
    result = await HybridRetriever(services).search("congés", ALICE)
    assert result.top[0].document_date.isoformat() == "2024-05-01"


async def test_both_indexes_failing_raises():
    from ragkit.core.errors import RetrievalError

    services = make_services(settings())

    async def boom(*a, **k):
        raise RuntimeError("down")

    services.vector_index.search = boom
    services.lexical_index.search = boom
    with pytest.raises(RetrievalError):
        await HybridRetriever(services).search("x y z", ALICE)


async def test_one_index_failing_degrades_gracefully():
    services = make_services(settings())
    await corpus(services)

    async def boom(*a, **k):
        raise RuntimeError("down")

    services.vector_index.search = boom
    result = await HybridRetriever(services).search("congés payés", ALICE)
    assert result.top and result.top[0].dense_rank is None and result.top[0].lexical_rank == 1


async def test_tracer_spans_per_stage():
    services = make_services(settings())
    await corpus(services)
    await HybridRetriever(services).search("congés", ALICE)
    assert services.tracer.paths == [
        "retrieval",
        "retrieval/rewrite",
        "retrieval/dense",
        "retrieval/lexical",
        "retrieval/fusion",
        "retrieval/rerank",
    ]
    assert "timings" in services.tracer.spans[0]["attributes"]


def test_retrieved_chunk_type_roundtrip():
    c = RetrievedChunk(chunk_id=uuid4(), document_id=uuid4(), score=1.0, content="x")
    assert c.rerank_score is None
