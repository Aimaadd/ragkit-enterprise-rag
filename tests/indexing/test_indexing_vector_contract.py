"""Contract tests every VectorIndex implementation must pass (identical filter semantics)."""

from __future__ import annotations

import uuid
from datetime import date

import pytest

from ragkit.core.models import DocumentStatus, SearchFilters

QUERY = "congés payés jours par an"


def flt(**kw) -> SearchFilters:
    kw.setdefault("principals", ["public"])
    return SearchFilters(**kw)


def ids(results) -> set:
    return {r.chunk_id for r in results}


@pytest.fixture
async def loaded(vector_backend, dataset):
    await vector_backend.ingest(dataset.all())
    return vector_backend, dataset


async def test_nearest_first_and_cosine_scores(loaded):
    backend, ds = loaded
    res = await backend.search(ds["conges"].content, flt(), k=5)
    assert res[0].chunk_id == ds["conges"].id
    assert res[0].score == pytest.approx(1.0, abs=1e-3)
    assert [r.score for r in res] == sorted((r.score for r in res), reverse=True)
    assert len(res) <= 5


async def test_scored_chunk_fields(loaded):
    backend, ds = loaded
    res = await backend.search(ds["conges"].content, flt(), k=1)
    r, c = res[0], ds["conges"]
    assert (r.document_id, r.content, r.title, r.url, r.version) == (
        c.document_id,
        c.content,
        "Politique de congés",
        c.url,
        "3",
    )
    assert (r.source_system, r.section_path, r.page, r.kind) == (
        "sharepoint",
        "RH > Congés",
        2,
        "chunk",
    )
    assert r.metadata == {"confidential": False}
    q = await backend.search(ds["question"].content, flt(kinds=["question"]), k=1)
    assert q[0].parent_id == ds["question"].parent_id and q[0].kind == "question"


async def test_default_filters_hide_non_active_expired_future_and_foreign_acl(loaded):
    backend, ds = loaded
    res = await backend.search(QUERY, flt(), k=50)
    assert not ids(res) & ds.ids("obsolete", "draft", "finance")
    # validity is only enforced when valid_at is given
    assert ds["expired"].id in ids(res) and ds["future"].id in ids(res)


async def test_acl_principals_intersection(loaded):
    backend, ds = loaded
    res = await backend.search(QUERY, flt(principals=["group:finance"]), k=50)
    assert ids(res) == ds.ids("finance")  # no 'public' principal: only the finance doc
    both = await backend.search(QUERY, flt(principals=["public", "group:finance"]), k=50)
    assert ds["finance"].id in ids(both) and ds["conges"].id in ids(both)
    assert not ids(await backend.search(QUERY, flt(principals=["nobody"]), k=50))
    assert await backend.search(QUERY, flt(principals=[]), k=50) == []
    it = await backend.search(QUERY, flt(principals=["group:it"]), k=50)
    assert ids(it) == ds.ids("english")  # multi-principal ACL


async def test_statuses(loaded):
    backend, ds = loaded
    obs = await backend.search(QUERY, flt(statuses=[DocumentStatus.OBSOLETE]), k=50)
    assert ids(obs) == ds.ids("obsolete")
    both = await backend.search(
        QUERY, flt(statuses=[DocumentStatus.OBSOLETE, DocumentStatus.DRAFT]), k=50
    )
    assert ids(both) == ds.ids("obsolete", "draft")
    assert await backend.search(QUERY, flt(statuses=[]), k=50) == []


async def test_scope_filters(loaded):
    backend, ds = loaded
    conf = await backend.search(QUERY, flt(source_systems=["confluence"]), k=50)
    assert ids(conf) == ds.ids("english")  # finance is not visible to 'public'
    fr = await backend.search(QUERY, flt(languages=["fr"]), k=50)
    assert ds["english"].id not in ids(fr) and ds["conges"].id in ids(fr)
    docs = await backend.search(QUERY, flt(document_ids=[ds["conges"].document_id]), k=50)
    assert ids(docs) == ds.ids("conges", "iso", "question")
    kinds = await backend.search(QUERY, flt(kinds=["question"]), k=50)
    assert ids(kinds) == ds.ids("question")
    # empty optional lists mean "no restriction"
    assert ds["conges"].id in ids(
        await backend.search(
            QUERY, flt(source_systems=[], languages=[], kinds=[], document_ids=[]), k=50
        )
    )


async def test_valid_at(loaded):
    backend, ds = loaded
    in_2023 = ids(await backend.search(QUERY, flt(valid_at=date(2023, 6, 1)), k=50))
    assert ds["expired"].id in in_2023  # inside [2022-01-01, 2023-12-31]
    assert not in_2023 & ds.ids("conges", "iso", "future")  # valid_from 2024 / 2030
    assert ds["english"].id in in_2023  # null bounds = unbounded
    in_2025 = ids(await backend.search(QUERY, flt(valid_at=date(2025, 1, 1)), k=50))
    assert ds["conges"].id in in_2025
    assert not in_2025 & ds.ids("expired", "future")
    assert ds["conges"].id in ids(await backend.search(QUERY, flt(valid_at=date(2024, 1, 1)), k=50))
    assert ds["expired"].id in ids(
        await backend.search(QUERY, flt(valid_at=date(2023, 12, 31)), k=50)
    )
    assert ds["expired"].id not in ids(
        await backend.search(QUERY, flt(valid_at=date(2024, 1, 1)), k=50)
    )


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"department": "RH"}, {"conges", "iso", "question"}),  # document metadata
        ({"confidential": True}, {"iso"}),  # chunk metadata
        ({"tags": "people"}, {"conges", "iso", "question"}),  # scalar in a stored list (document)
        ({"tags": "iso"}, {"iso"}),  # scalar in a stored list (chunk)
        ({"tags": ["people", "policy"]}, {"conges", "iso", "question"}),  # list subset
        ({"level": 2}, {"conges", "iso", "question"}),  # numbers
        ({"level": 3}, set()),  # finance is not visible to 'public'
        ({"draft": False}, {"conges", "iso", "question"}),  # booleans stay distinct from 0/"false"
        ({"level": "2"}, set()),  # ... and from strings
        ({"owner": {"team": "paie"}}, {"conges", "iso", "question"}),  # nested containment
        ({"owner": {"team": "rh"}}, set()),
        ({"department": "RH", "confidential": True}, {"iso"}),  # keys are AND-ed
        ({"department": "Finance"}, set()),
        ({"missing": "x"}, set()),
    ],
)
async def test_metadata_equality(loaded, metadata, expected):
    backend, ds = loaded
    res = await backend.search(QUERY, flt(metadata=metadata), k=50)
    assert ids(res) == ds.ids(*expected)


async def test_filters_apply_before_ranking(vector_backend, chunk_factory):
    """k=1 with the best matches forbidden must still return the best *allowed* chunk."""
    secret_doc, ok_doc = uuid.uuid4(), uuid.uuid4()
    secret = [
        chunk_factory(
            f"vacances été planning équipe numéro {i}", doc=secret_doc, index=i, acl=["group:x"]
        )
        for i in range(12)
    ]
    allowed = chunk_factory("planning vacances", doc=ok_doc, acl=["public"])
    await vector_backend.ingest([*secret, allowed])
    res = await vector_backend.search("vacances été planning équipe", flt(), k=1)
    assert [r.chunk_id for r in res] == [allowed.id]


async def test_upsert_is_idempotent_and_updates_content(vector_backend, chunk_factory):
    c = chunk_factory("première version du texte sur les congés")
    await vector_backend.ingest([c])
    await vector_backend.ingest(
        [c.model_copy(update={"content": "seconde version du texte sur les congés"})]
    )
    res = await vector_backend.search("version du texte sur les congés", flt(), k=10)
    assert [r.chunk_id for r in res] == [c.id]
    assert "seconde" in res[0].content


async def test_update_document_access(loaded):
    backend, ds = loaded
    doc = ds["finance"].document_id
    assert ds["finance"].id not in ids(await backend.search(QUERY, flt(), k=50))
    await backend.set_access(doc, ["public"], DocumentStatus.ACTIVE)
    assert ds["finance"].id in ids(await backend.search(QUERY, flt(), k=50))
    await backend.set_access(doc, ["public"], DocumentStatus.OBSOLETE)
    assert ds["finance"].id not in ids(await backend.search(QUERY, flt(), k=50))
    assert ds["finance"].id in ids(
        await backend.search(QUERY, flt(statuses=[DocumentStatus.OBSOLETE]), k=50)
    )
    await backend.set_access(doc, ["group:finance"], DocumentStatus.ACTIVE)
    assert ds["finance"].id not in ids(await backend.search(QUERY, flt(), k=50))
    assert ids(await backend.search(QUERY, flt(principals=["group:finance"]), k=50)) == {
        ds["finance"].id
    }


async def test_delete_document(loaded):
    backend, ds = loaded
    await backend.remove(ds["conges"].document_id)
    res = ids(await backend.search(QUERY, flt(), k=50))
    assert not res & ds.ids("conges", "iso", "question")
    assert ds["expired"].id in res
    await backend.remove(ds["conges"].document_id)  # idempotent


async def test_empty_index_and_k(vector_backend, chunk_factory):
    assert await vector_backend.search("rien", flt(), k=5) == []
    await vector_backend.ingest(
        [chunk_factory(f"texte numéro {i} sur les congés") for i in range(5)]
    )
    assert len(await vector_backend.search("texte sur les congés", flt(), k=3)) == 3
    assert await vector_backend.search("texte", flt(), k=0) == []


async def test_dimension_mismatch_raises(vector_backend, chunk_factory):
    bad = chunk_factory("x").model_copy(update={"embedding": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError):
        await vector_backend.index.upsert([bad])
    with pytest.raises(ValueError):
        await vector_backend.index.search([0.1, 0.2], flt(), 3)
    with pytest.raises(ValueError):
        await vector_backend.index.upsert([chunk_factory("no embedding")])
