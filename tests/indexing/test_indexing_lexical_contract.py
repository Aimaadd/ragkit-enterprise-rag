"""Contract tests every LexicalIndex implementation must pass (same filter semantics as dense)."""

from __future__ import annotations

import uuid
from datetime import date

import pytest

from ragkit.core.models import DocumentStatus, SearchFilters


def flt(**kw) -> SearchFilters:
    kw.setdefault("principals", ["public"])
    return SearchFilters(**kw)


def ids(results) -> set:
    return {r.chunk_id for r in results}


@pytest.fixture
async def loaded(lexical_backend, dataset):
    await lexical_backend.ingest(dataset.all())
    return lexical_backend, dataset


async def test_ranking_and_positive_scores(loaded):
    backend, ds = loaded
    res = await backend.search("congés payés vingt-cinq jours ouvrés", flt(), k=5)
    assert res[0].chunk_id == ds["conges"].id
    assert all(r.score > 0 for r in res)
    assert [r.score for r in res] == sorted((r.score for r in res), reverse=True)


async def test_scored_chunk_fields(loaded):
    backend, ds = loaded
    res = await backend.search("congés payés vingt-cinq jours ouvrés", flt(), k=1)
    r = res[0]
    assert (r.document_id, r.content, r.title, r.version) == (
        ds["conges"].document_id,
        ds["conges"].content,
        "Politique de congés",
        "3",
    )
    assert (r.source_system, r.section_path, r.page, r.kind) == (
        "sharepoint",
        "RH > Congés",
        2,
        "chunk",
    )
    assert r.metadata == {"confidential": False}
    q = await backend.search("Combien de jours", flt(kinds=["question"]), k=3)
    assert ids(q) == ds.ids("question") and q[0].parent_id == ds["question"].parent_id


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("electricite", "stem"),  # accent folding
        ("document installation archivée", "stem"),  # plural / feminine stemming
        ("ISO-27001", "iso"),  # code kept as a token
        ("PRC-042", "iso"),
        ("norme ISO 27001", "iso"),  # code written with a space
        ("RH", "synonym"),  # synonyms: rh == ressources humaines
        ("onboarding checklist", "english"),
        ("CONGÉS PAYÉS vingt-cinq", "conges"),  # case
    ],
)
async def test_analysis_matches(loaded, query, expected):
    backend, ds = loaded
    res = await backend.search(query, flt(), k=3)
    assert res and res[0].chunk_id == ds[expected].id, [r.content[:40] for r in res]


async def test_or_fallback_and_noise(loaded):
    backend, ds = loaded
    res = await backend.search("congés télétravail inexistantmot", flt(), k=5)
    assert ds["conges"].id in ids(res)  # not every term must match
    assert await backend.search("zzzzqqq", flt(), k=5) == []
    assert await backend.search("les de la des", flt(), k=5) == []  # only stopwords
    assert await backend.search("   ", flt(), k=5) == []
    await backend.search('"quoted (phrase' + " & | ! ' : *", flt(), k=5)  # must not raise


async def test_default_filters(loaded):
    backend, ds = loaded
    res = ids(await backend.search("congés payés prime salariés", flt(), k=50))
    assert not res & ds.ids("obsolete", "draft", "finance")
    assert ds["conges"].id in res and ds["expired"].id in res


async def test_acl_principals_intersection(loaded):
    backend, ds = loaded
    q = "budget comité finance onboarding checklist"
    assert ids(await backend.search(q, flt(principals=["group:finance"]), k=50)) == ds.ids(
        "finance"
    )
    assert ids(
        await backend.search(q, flt(principals=["public", "group:finance"]), k=50)
    ) == ds.ids("finance", "english")
    assert not await backend.search(q, flt(principals=["nobody"]), k=50)
    assert await backend.search(q, flt(principals=[]), k=50) == []
    assert ids(await backend.search(q, flt(principals=["group:it"]), k=50)) == ds.ids("english")


async def test_statuses(loaded):
    backend, ds = loaded
    q = "congés payés politique brouillon télétravail"
    assert ids(await backend.search(q, flt(statuses=[DocumentStatus.OBSOLETE]), k=50)) == ds.ids(
        "obsolete"
    )
    both = await backend.search(
        q, flt(statuses=[DocumentStatus.OBSOLETE, DocumentStatus.DRAFT]), k=50
    )
    assert ids(both) == ds.ids("obsolete", "draft")
    assert await backend.search(q, flt(statuses=[]), k=50) == []


async def test_scope_filters(loaded):
    backend, ds = loaded
    q = "congés payés onboarding checklist"
    assert ids(await backend.search(q, flt(source_systems=["confluence"]), k=50)) == ds.ids(
        "english"
    )
    assert ids(await backend.search(q, flt(languages=["en"]), k=50)) == ds.ids("english")
    docs = await backend.search(q, flt(document_ids=[ds["conges"].document_id]), k=50)
    assert ids(docs) == ds.ids("conges", "question")
    assert ids(await backend.search(q, flt(kinds=["question"]), k=50)) == ds.ids("question")
    assert ds["conges"].id in ids(
        await backend.search(
            q, flt(source_systems=[], languages=[], kinds=[], document_ids=[]), k=50
        )
    )


async def test_valid_at(loaded):
    backend, ds = loaded
    q = "congés payés prime règlement onboarding"
    in_2023 = ids(await backend.search(q, flt(valid_at=date(2023, 6, 1)), k=50))
    assert {ds["expired"].id, ds["english"].id} <= in_2023
    assert not in_2023 & ds.ids("conges", "question", "future")
    in_2025 = ids(await backend.search(q, flt(valid_at=date(2025, 1, 1)), k=50))
    assert ds["conges"].id in in_2025 and not in_2025 & ds.ids("expired", "future")
    assert ds["expired"].id in ids(await backend.search(q, flt(valid_at=date(2023, 12, 31)), k=50))
    assert ds["expired"].id not in ids(
        await backend.search(q, flt(valid_at=date(2024, 1, 1)), k=50)
    )


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"department": "RH"}, {"conges", "question"}),
        ({"confidential": False}, {"conges"}),
        ({"tags": "people"}, {"conges", "question"}),
        ({"tags": ["people", "policy"]}, {"conges", "question"}),
        ({"level": 2}, {"conges", "question"}),
        ({"draft": False}, {"conges", "question"}),
        ({"level": "2"}, set()),
        ({"owner": {"team": "paie"}}, {"conges", "question"}),
        ({"owner": {"team": "rh"}}, set()),
        ({"missing": "x"}, set()),
    ],
)
async def test_metadata_equality(loaded, metadata, expected):
    backend, ds = loaded
    res = await backend.search("congés payés jours", flt(metadata=metadata), k=50)
    assert ids(res) == ds.ids(*expected)


async def test_filters_apply_before_ranking(lexical_backend, chunk_factory):
    secret = [
        chunk_factory(f"vacances été planning équipe numéro {i}", doc=uuid.uuid4(), acl=["group:x"])
        for i in range(12)
    ]
    allowed = chunk_factory("planning vacances", acl=["public"])
    await lexical_backend.ingest([*secret, allowed])
    res = await lexical_backend.search("vacances été planning équipe", flt(), k=1)
    assert [r.chunk_id for r in res] == [allowed.id]


async def test_upsert_is_idempotent_and_updates_content(lexical_backend, chunk_factory):
    c = chunk_factory("première version du texte sur les congés")
    await lexical_backend.ingest([c])
    await lexical_backend.ingest(
        [c.model_copy(update={"content": "seconde version du texte sur les congés"})]
    )
    res = await lexical_backend.search("version texte congés", flt(), k=10)
    assert [r.chunk_id for r in res] == [c.id]
    assert "seconde" in res[0].content
    assert await lexical_backend.search("première", flt(), k=10) == []


async def test_update_document_access(loaded):
    backend, ds = loaded
    doc, q = ds["finance"].document_id, "budget prévisionnel comité"
    assert not await backend.search(q, flt(), k=10)
    await backend.set_access(doc, ["public"], DocumentStatus.ACTIVE)
    assert ids(await backend.search(q, flt(), k=10)) == ds.ids("finance")
    await backend.set_access(doc, ["public"], DocumentStatus.OBSOLETE)
    assert not await backend.search(q, flt(), k=10)
    assert ids(await backend.search(q, flt(statuses=[DocumentStatus.OBSOLETE]), k=10)) == ds.ids(
        "finance"
    )
    await backend.set_access(doc, ["group:finance"], DocumentStatus.ACTIVE)
    assert not await backend.search(q, flt(), k=10)
    assert ids(await backend.search(q, flt(principals=["group:finance"]), k=10)) == ds.ids(
        "finance"
    )


async def test_delete_document(loaded):
    backend, ds = loaded
    await backend.remove(ds["conges"].document_id)
    res = ids(await backend.search("congés payés jours", flt(), k=50))
    assert not res & ds.ids("conges", "question")
    await backend.remove(ds["conges"].document_id)  # idempotent


async def test_empty_index_and_k(lexical_backend, chunk_factory):
    assert await lexical_backend.search("rien", flt(), k=5) == []
    await lexical_backend.ingest(
        [chunk_factory(f"texte numéro {i} sur les congés") for i in range(5)]
    )
    assert len(await lexical_backend.search("texte congés", flt(), k=3)) == 3
    assert await lexical_backend.search("texte", flt(), k=0) == []
