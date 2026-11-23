import asyncio
import base64
from uuid import uuid4

import pytest

from ragkit.core.config import ConnectorConfig, EnrichmentConfig, IngestionConfig, Settings
from ragkit.core.errors import ConfigError
from ragkit.core.models import (
    ConnectorEvent,
    DocumentStatus,
    EventKind,
    SourceDocument,
)
from ragkit.ingestion.chunkers.structured import StructuredChunker
from ragkit.ingestion.pipeline import (
    DEAD_LETTER_TOPIC,
    DOCUMENTS_TOPIC,
    IngestionPipeline,
    event_from_payload,
    event_to_payload,
)
from ragkit.ingestion.testing import FakeConnector, FakeLLM, make_pdf, make_services

BODY_V1 = "# Congés\n\n## Règles\n\nLe salarié acquiert 25 jours de congés payés par an. " * 3
BODY_V2 = "# Congés\n\n## Règles\n\nLe salarié acquiert 30 jours de congés payés par an. " * 3


def settings(**ingestion) -> Settings:
    return Settings(
        connectors=[
            ConnectorConfig(name="fs", type="fake", default_acl=["grp:all"], metadata={"team": "rh"}),
            ConnectorConfig(name="sp", type="fake", default_acl=["public"]),
        ],
        ingestion=IngestionConfig(**ingestion),
    )


def doc(
    source_id: str = "a.md",
    body: str = BODY_V1,
    *,
    version: str | None = None,
    acl: list[str] | None = None,
    status: DocumentStatus = DocumentStatus.ACTIVE,
    title: str = "Congés payés",
    content: bytes | None = None,
    mime: str = "text/markdown",
    filename: str | None = None,
) -> SourceDocument:
    return SourceDocument(
        source_system="fake", source_id=source_id, title=title,
        content=content if content is not None else body.encode(), mime_type=mime,
        filename=filename or source_id, version=version, acl=acl or [], status=status,
        metadata={"lang_hint": "fr"},
    )


def upsert(d: SourceDocument, connector: str = "fs") -> ConnectorEvent:
    return ConnectorEvent(kind=EventKind.UPSERT, connector=connector, source_system="fake",
                          source_id=d.source_id, document=d)


def event(kind: EventKind, source_id: str, connector: str = "fs", acl: list[str] | None = None) -> ConnectorEvent:
    return ConnectorEvent(kind=kind, connector=connector, source_system="fake", source_id=source_id, acl=acl)


def build(cfg: Settings | None = None, connector_events=None, **kw):
    cfg = cfg or settings()
    connectors = [
        FakeConnector(cfg.connectors[0], events=connector_events or [], **kw),
        FakeConnector(cfg.connectors[1]),
    ]
    services = make_services(cfg, connectors=connectors)
    pipeline = IngestionPipeline(services)
    pipeline.retry_backoff_s = 0
    return services, pipeline, connectors[0]


# --------------------------------------------------------------------------- upsert


async def test_upsert_writes_everything_in_order():
    services, pipeline, _ = build()
    assert await pipeline.process_event(upsert(doc())) == "upserted"
    [rec] = await services.metadata.list_documents()
    assert rec.acl == ["grp:all"]  # connector default_acl
    assert rec.metadata["team"] == "rh" and rec.metadata["lang_hint"] == "fr"  # connector metadata merged
    assert rec.connector == "fs" and rec.language == "fr"
    sha = rec.content_hash
    assert rec.raw_object_key.startswith("raw/fake/") and rec.raw_object_key.endswith(sha)
    assert services.objects.data[rec.raw_object_key] == BODY_V1.encode()

    chunks = await services.metadata.get_document_chunks(rec.id)
    assert chunks and [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for idx in (services.vector_index, services.lexical_index):
        rows = idx.for_document(rec.id)
        assert {r.id for r in rows} == {c.id for c in chunks}
        r = rows[0]
        assert r.acl == ["grp:all"] and r.status is DocumentStatus.ACTIVE and r.title == "Congés payés"
        assert r.source_system == "fake" and r.language == "fr" and r.doc_metadata["team"] == "rh"
    assert services.vector_index.for_document(rec.id)[0].embedding_model == "fake-embed-v1"
    assert len(services.vector_index.for_document(rec.id)[0].embedding) == 32
    assert rec.metadata["indexed"] is True


async def test_unchanged_document_is_skipped_without_embedding():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc()))
    calls = len(services.embedder.calls)
    assert await pipeline.process_event(upsert(doc())) == "unchanged"
    assert len(services.embedder.calls) == calls
    assert len(await services.metadata.list_documents()) == 1


async def test_acl_or_status_change_updates_access_without_reembedding():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc()))
    [rec] = await services.metadata.list_documents()
    calls = len(services.embedder.calls)
    assert await pipeline.process_event(upsert(doc(acl=["grp:rh", "user:bob"]))) == "acl_updated"
    assert len(services.embedder.calls) == calls
    after = await services.metadata.get_document(rec.id)
    assert after.acl == ["grp:rh", "user:bob"]
    for idx in (services.vector_index, services.lexical_index):
        assert idx.access_calls[-1] == (rec.id, ["grp:rh", "user:bob"], DocumentStatus.ACTIVE)
        assert all(r.acl == ["grp:rh", "user:bob"] for r in idx.for_document(rec.id))
    assert await pipeline.process_event(upsert(doc(acl=["grp:rh", "user:bob"], status=DocumentStatus.DRAFT))) == "acl_updated"
    assert (await services.metadata.get_document(rec.id)).status is DocumentStatus.DRAFT
    assert all(r.status is DocumentStatus.DRAFT for r in services.vector_index.for_document(rec.id))
    assert len(services.embedder.calls) == calls


async def test_new_version_marks_previous_obsolete_and_keeps_it_indexed():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc(version="1")))
    await pipeline.process_event(upsert(doc(version="2", body=BODY_V2)))
    docs = await services.metadata.list_documents()
    assert len(docs) == 2
    v1 = next(d for d in docs if d.version == "1")
    v2 = next(d for d in docs if d.version == "2")
    assert v1.status is DocumentStatus.OBSOLETE and v2.status is DocumentStatus.ACTIVE
    assert (v1.id, DocumentStatus.OBSOLETE) in services.metadata.status_calls
    for idx in (services.vector_index, services.lexical_index):
        assert all(r.status is DocumentStatus.OBSOLETE for r in idx.for_document(v1.id))
        assert all(r.status is DocumentStatus.ACTIVE for r in idx.for_document(v2.id))
        assert idx.for_document(v1.id) and idx.for_document(v2.id)
    assert v2.metadata["previous_versions"] == [str(v1.id)]
    # re-sending v2 is a no-op
    assert await pipeline.process_event(upsert(doc(version="2", body=BODY_V2))) == "unchanged"


async def test_version_replaced_in_place_when_keep_versions_disabled():
    services, pipeline, _ = build(settings(keep_versions=False))
    await pipeline.process_event(upsert(doc(version="1")))
    [first] = await services.metadata.list_documents()
    old_chunks = {c.id for c in await services.metadata.get_document_chunks(first.id)}
    old_key = first.raw_object_key
    await pipeline.process_event(upsert(doc(version="2", body=BODY_V2)))
    [rec] = await services.metadata.list_documents()
    assert rec.id == first.id and rec.version == "2" and rec.status is DocumentStatus.ACTIVE
    new_chunks = {c.id for c in await services.metadata.get_document_chunks(rec.id)}
    assert new_chunks.isdisjoint(old_chunks)
    assert {r.id for r in services.vector_index.for_document(rec.id)} == new_chunks
    assert {r.id for r in services.lexical_index.rows.values()} == new_chunks
    assert old_key not in services.objects.data


async def test_same_version_changed_content_replaces_in_place_even_with_keep_versions():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc()))
    await pipeline.process_event(upsert(doc(body=BODY_V2)))
    [rec] = await services.metadata.list_documents()
    assert rec.status is DocumentStatus.ACTIVE
    texts = " ".join(r.content for r in services.vector_index.for_document(rec.id))
    assert "30 jours" in texts and "25 jours" not in texts


async def test_delete_removes_all_versions_everywhere():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc(version="1")))
    await pipeline.process_event(upsert(doc(version="2", body=BODY_V2)))
    await pipeline.process_event(upsert(doc("other.md", "# Autre\n\nAutre document sur les notes de frais.")))
    assert await pipeline.process_event(event(EventKind.DELETE, "a.md")) == "deleted"
    docs = await services.metadata.list_documents()
    assert [d.source_id for d in docs] == ["other.md"]
    keep = docs[0].id
    for idx in (services.vector_index, services.lexical_index):
        assert {r.document_id for r in idx.rows.values()} == {keep}
    assert set(services.objects.data) == {docs[0].raw_object_key}
    assert await pipeline.process_event(event(EventKind.DELETE, "a.md")) == "unchanged"


async def test_deleted_status_in_upsert_acts_as_delete():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc()))
    assert await pipeline.process_event(upsert(doc(status=DocumentStatus.DELETED))) == "deleted"
    assert await services.metadata.list_documents() == []


async def test_acl_update_applies_to_all_versions_and_both_indexes():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc(version="1")))
    await pipeline.process_event(upsert(doc(version="2", body=BODY_V2)))
    calls = len(services.embedder.calls)
    assert await pipeline.process_event(event(EventKind.ACL_UPDATE, "a.md", acl=["grp:legal"])) == "acl_updated"
    for d in await services.metadata.list_documents():
        assert d.acl == ["grp:legal"]
        for idx in (services.vector_index, services.lexical_index):
            assert all(r.acl == ["grp:legal"] for r in idx.for_document(d.id))
    assert len(services.embedder.calls) == calls
    # obsolete version keeps its status
    statuses = {d.version: d.status for d in await services.metadata.list_documents()}
    assert statuses == {"1": DocumentStatus.OBSOLETE, "2": DocumentStatus.ACTIVE}
    assert await pipeline.process_event(event(EventKind.ACL_UPDATE, "a.md", acl=["grp:legal"])) == "unchanged"
    assert await pipeline.process_event(event(EventKind.ACL_UPDATE, "ghost.md", acl=["x"])) == "unchanged"
    assert await pipeline.process_event(event(EventKind.SEEN, "a.md")) == "seen"


async def test_embedding_batches_follow_settings():
    services, pipeline, _ = build(settings(embed_batch_size=2))
    big = "\n\n".join(f"## Section {i}\n\n" + "Phrase de contenu utile pour le test. " * 60 for i in range(5))
    await pipeline.process_event(upsert(doc(body="# Gros\n\n" + big)))
    assert len(services.embedder.calls) >= 2
    assert all(len(c) <= 2 for c in services.embedder.calls)


# --------------------------------------------------------------------------- sync


async def test_sync_connector_report_cursor_and_full():
    cfg = settings()
    events = [upsert(doc("a.md")), upsert(doc("b.md", "# B\n\nContenu B sur les notes de frais.")),
              event(EventKind.SEEN, "c.md")]
    services, pipeline, conn = build(cfg, events, emits_deletes=True)
    r1 = await pipeline.sync_connector("fs")
    assert (r1.upserted, r1.unchanged, r1.failed) == (2, 0, 0) and r1.cursor == "cursor-1"
    assert r1.finished_at is not None and conn.received_cursors == [None]
    assert await services.metadata.get_cursor("fs") == "cursor-1"
    r2 = await pipeline.sync_connector("fs")
    assert (r2.upserted, r2.unchanged) == (0, 2) and conn.received_cursors[-1] == "cursor-1"
    await pipeline.sync_connector("fs", full=True)
    assert conn.received_cursors[-1] is None
    with pytest.raises(ConfigError):
        await pipeline.sync_connector("nope")
    reports = await pipeline.sync_all()
    assert [r.connector for r in reports] == ["fs", "sp"]


async def test_fatal_connector_error_keeps_cursor_and_skips_reconciliation():
    services, pipeline, conn = build(settings(), [upsert(doc("a.md"))])
    await pipeline.sync_connector("fs")
    assert await services.metadata.get_cursor("fs") == "cursor-1"
    conn.events = []
    conn.cursor = "cursor-2"
    conn.error = RuntimeError("auth expired")
    report = await pipeline.sync_connector("fs")
    assert any("auth expired" in e for e in report.errors) and report.cursor is None
    assert await services.metadata.get_cursor("fs") == "cursor-1"
    assert len(await services.metadata.list_documents()) == 1  # not reconciled away
    reports = await pipeline.sync_all()  # never raises
    assert reports[0].errors


async def test_reconciliation_deletes_unseen_documents_for_connectors_without_delete_events():
    first = [upsert(doc("a.md")), upsert(doc("b.md", "# B\n\nContenu B.")), upsert(doc("c.md", "# C\n\nContenu C."))]
    services, pipeline, conn = build(settings(), first, emits_deletes=False)
    await pipeline.sync_connector("fs")
    assert len(await services.metadata.list_documents()) == 3
    conn.events = [event(EventKind.SEEN, "a.md"), upsert(doc("b.md", "# B\n\nContenu B.", acl=["grp:x"]))]
    report = await pipeline.sync_connector("fs")
    assert report.deleted == 1 and report.acl_updated == 1
    remaining = {d.source_id for d in await services.metadata.list_documents()}
    assert remaining == {"a.md", "b.md"}
    assert {r.document_id for r in services.vector_index.rows.values()} == {
        d.id for d in await services.metadata.list_documents()
    }


async def test_no_reconciliation_when_connector_emits_deletes():
    first = [upsert(doc("a.md")), upsert(doc("b.md", "# B\n\nContenu B."))]
    services, pipeline, conn = build(settings(), first, emits_deletes=True)
    await pipeline.sync_connector("fs")
    conn.events = [event(EventKind.DELETE, "b.md")]
    report = await pipeline.sync_connector("fs")
    assert report.deleted == 1
    assert [d.source_id for d in await services.metadata.list_documents()] == ["a.md"]
    conn.events = []
    await pipeline.sync_connector("fs")
    assert len(await services.metadata.list_documents()) == 1


async def test_full_sync_reconciles_even_when_connector_emits_deletes():
    first = [upsert(doc("a.md")), upsert(doc("b.md", "# B\n\nContenu B."))]
    services, pipeline, conn = build(settings(), first, emits_deletes=True)
    await pipeline.sync_connector("fs")
    conn.events = [event(EventKind.SEEN, "a.md")]  # b.md deleted while the delta token was lost
    report = await pipeline.sync_connector("fs", full=True)
    assert report.deleted == 1
    assert [d.source_id for d in await services.metadata.list_documents()] == ["a.md"]


async def test_identical_content_from_two_sources_keeps_separate_raw_objects():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc("a.md")))
    await pipeline.process_event(upsert(doc("copy-of-a.md")))
    a, copy = sorted(await services.metadata.list_documents(), key=lambda d: d.source_id)
    assert a.raw_object_key != copy.raw_object_key
    await pipeline.process_event(event(EventKind.DELETE, "a.md"))
    assert copy.raw_object_key in services.objects.data
    assert await pipeline.reindex([copy.id]) == 1


async def test_acl_updates_in_sync_are_processed_inline_even_via_queue():
    events = [upsert(doc("a.md"))]
    services, pipeline, conn = build(settings(), events, emits_deletes=True)
    await pipeline.sync_connector("fs")
    conn.events = [event(EventKind.ACL_UPDATE, "a.md", acl=["grp:new"]), upsert(doc("b.md", "# B\n\nContenu B."))]
    report = await pipeline.sync_connector("fs", via_queue=True)
    assert report.acl_updated == 1
    [a] = [d for d in await services.metadata.list_documents() if d.source_id == "a.md"]
    assert a.acl == ["grp:new"]
    published = services.queue.published[DOCUMENTS_TOPIC]
    assert len(published) == 1 and published[0]["source_id"] == "b.md"
    assert len(await services.metadata.list_documents()) == 1  # b.md only queued


async def test_queue_payload_roundtrip_with_binary_content():
    raw = bytes(range(256)) * 4
    ev = upsert(doc("bin", content=raw, mime="application/octet-stream"))
    payload = event_to_payload(ev)
    assert payload["document"]["content"] == base64.b64encode(raw).decode()
    back = event_from_payload({**payload, "error": "boom", "stage": "parse"})  # dead-letter payloads too
    assert back.document.content == raw and back.source_id == "bin"


# --------------------------------------------------------------------------- failures


async def test_failure_is_retried_then_dead_lettered_without_aborting_sync():
    bad = doc("broken.pdf", content=b"%PDF-1.4 not really", mime="application/pdf")
    events = [upsert(doc("a.md")), upsert(bad), upsert(doc("c.md", "# C\n\nContenu C."))]
    services, pipeline, _ = build(settings(max_attempts=3), events, emits_deletes=True)
    report = await pipeline.sync_connector("fs")
    assert (report.upserted, report.failed) == (2, 1) and "broken.pdf" in report.errors[0]
    [failure] = await services.metadata.list_failures("fs")
    assert failure.stage == "parse" and failure.attempts == 3 and failure.source_id == "broken.pdf"
    [dead] = services.queue.published[DEAD_LETTER_TOPIC]
    assert dead["source_id"] == "broken.pdf" and dead["stage"] == "parse" and dead["attempts"] == 3
    assert "error" in dead and event_from_payload(dead).document.content == bad.content
    assert await services.metadata.get_cursor("fs") == "cursor-1"  # per-document failure != fatal
    assert {d.source_id for d in await services.metadata.list_documents()} == {"a.md", "c.md"}


async def test_transient_failures_are_retried():
    services, pipeline, _ = build(settings(max_attempts=3))
    services.embedder.fail_times = 2
    assert await pipeline.process_event(upsert(doc())) == "upserted"
    assert await services.metadata.list_failures() == []
    services.embedder.fail_times = 5
    assert await pipeline.process_event(upsert(doc("b.md", "# B\n\nAutre."))) == "failed"
    [f] = await services.metadata.list_failures()
    assert f.stage == "embed" and f.attempts == 3
    # nothing half-written for the failed document
    assert {d.source_id for d in await services.metadata.list_documents()} == {"a.md"}


async def test_crash_between_metadata_and_index_is_recovered_by_next_event():
    services, pipeline, _ = build(settings(max_attempts=1))
    original = services.vector_index.upsert
    state = {"fail": True}

    async def flaky(chunks):
        if state["fail"]:
            raise RuntimeError("index down")
        await original(chunks)

    services.vector_index.upsert = flaky
    assert await pipeline.process_event(upsert(doc())) == "failed"
    [rec] = await services.metadata.list_documents()
    assert rec.metadata["indexed"] is False
    state["fail"] = False
    assert await pipeline.process_event(upsert(doc())) == "upserted"  # not 'unchanged'
    [rec] = await services.metadata.list_documents()
    assert rec.metadata["indexed"] is True
    ids = {c.id for c in await services.metadata.get_document_chunks(rec.id)}
    assert {r.id for r in services.vector_index.rows.values()} == ids == {r.id for r in services.lexical_index.rows.values()}


async def test_concurrency_is_bounded():
    services, pipeline, _ = build(settings(concurrency=2))
    running = {"now": 0, "max": 0}
    original = services.embedder.embed_documents

    async def slow(texts):
        running["now"] += 1
        running["max"] = max(running["max"], running["now"])
        await asyncio.sleep(0.02)
        running["now"] -= 1
        return await original(texts)

    services.embedder.embed_documents = slow
    await asyncio.gather(
        *(pipeline.process_event(upsert(doc(f"d{i}.md", f"# D{i}\n\nContenu {i}."))) for i in range(8))
    )
    assert running["max"] == 2
    assert len(await services.metadata.list_documents()) == 8


async def test_same_document_events_are_serialized():
    services, pipeline, _ = build()
    results = await asyncio.gather(*(pipeline.process_event(upsert(doc())) for _ in range(4)))
    assert sorted(results) == ["unchanged"] * 3 + ["upserted"]
    assert len(await services.metadata.list_documents()) == 1


# --------------------------------------------------------------------------- misc APIs


async def test_ingest_bytes_and_delete_document():
    services, pipeline, _ = build()
    rec = await pipeline.ingest_bytes(
        content=b"# Procedure\n\nEnvoyer la facture au service comptable.", filename="proc.md",
        title="Procédure facture", acl=["grp:fin"], metadata={"owner_team": "fin"},
    )
    assert rec.connector == "upload" and rec.title == "Procédure facture" and rec.acl == ["grp:fin"]
    assert rec.mime_type == "text/markdown" and rec.metadata["owner_team"] == "fin"
    assert services.vector_index.for_document(rec.id)
    again = await pipeline.ingest_bytes(content=b"# Procedure\n\nEnvoyer la facture au service comptable.", filename="proc.md", acl=["grp:fin"])
    assert again.id == rec.id
    docx = pytest.importorskip("docx")
    import io

    d = docx.Document()
    d.add_heading("Note", 1)
    d.add_paragraph("Texte de la note.")
    buf = io.BytesIO()
    d.save(buf)
    rec2 = await pipeline.ingest_bytes(content=buf.getvalue(), filename="note.docx")
    assert rec2.title == "Note" and rec2.acl == ["public"]
    await pipeline.delete_document(rec.id)
    assert await services.metadata.get_document(rec.id) is None
    assert services.vector_index.for_document(rec.id) == [] and rec.raw_object_key not in services.objects.data
    await pipeline.delete_document(uuid4())  # unknown id: no-op
    with pytest.raises(Exception, match="parse"):
        await pipeline.ingest_bytes(content=b"%PDF-broken", filename="x.pdf")


async def test_pdf_ingestion_end_to_end_keeps_pages():
    pdf = make_pdf([["Manuel", "1 Introduction", "Texte de la première page du manuel."],
                    ["Manuel", "2 Suite", "Texte de la deuxième page."], ["Manuel", "Fin du texte."]])
    services, pipeline, _ = build()
    services.chunker = StructuredChunker(target_tokens=30, min_tokens=5, max_tokens=80, overlap_tokens=0)
    rec = await pipeline.ingest_bytes(content=pdf, filename="manuel.pdf", title="Manuel")
    chunks = await services.metadata.get_document_chunks(rec.id)
    assert {c.page for c in chunks} >= {1, 2}
    assert rec.metadata["page_count"] == 3


async def test_reindex_rebuilds_chunks_and_embeddings_from_raw_objects():
    services, pipeline, _ = build()
    long = "# Doc\n\n" + "\n\n".join(f"## Partie {i}\n\n" + "Contenu détaillé de la partie. " * 40 for i in range(4))
    await pipeline.process_event(upsert(doc("a.md", long)))
    await pipeline.process_event(upsert(doc("b.md", "# B\n\nCourt document sur les notes de frais.")))
    docs = {d.source_id: d for d in await services.metadata.list_documents()}
    before = {c.id for c in await services.metadata.get_document_chunks(docs["a.md"].id)}
    assert len(before) >= 2

    services.embedder.model_name = "fake-embed-v2"
    services.chunker = StructuredChunker(target_tokens=60, min_tokens=20, max_tokens=120, overlap_tokens=10)
    pipeline.services.chunker = services.chunker
    assert await pipeline.reindex([docs["a.md"].id]) == 1
    after = await services.metadata.get_document_chunks(docs["a.md"].id)
    assert len(after) > len(before) and {c.id for c in after}.isdisjoint(before)
    rows = services.vector_index.for_document(docs["a.md"].id)
    assert {r.id for r in rows} == {c.id for c in after} == {r.id for r in services.lexical_index.for_document(docs["a.md"].id)}
    assert {r.embedding_model for r in rows} == {"fake-embed-v2"}
    # b.md untouched until reindexing everything
    assert {r.embedding_model for r in services.vector_index.for_document(docs["b.md"].id)} == {"fake-embed-v1"}
    assert await pipeline.reindex() == 2
    assert {r.embedding_model for r in services.vector_index.rows.values()} == {"fake-embed-v2"}
    assert (await services.metadata.get_document(docs["a.md"].id)).acl == ["grp:all"]


async def test_reindex_skips_documents_whose_raw_object_is_missing():
    services, pipeline, _ = build()
    await pipeline.process_event(upsert(doc("a.md")))
    await pipeline.process_event(upsert(doc("b.md", "# B\n\nAutre document.")))
    a = (await services.metadata.get_document_by_source("fake", "a.md"))
    del services.objects.data[a.raw_object_key]
    assert await pipeline.reindex() == 1
    [f] = await services.metadata.list_failures()
    assert f.source_id == "a.md" and f.stage == "fetch"


async def test_duplicates_are_flagged_not_dropped():
    services, pipeline, _ = build()
    text = "# Règlement\n\n" + " ".join(f"Article {i} : la règle numéro {i} s'applique à tous les salariés." for i in range(60))
    await pipeline.process_event(upsert(doc("orig.md", text)))
    await pipeline.process_event(upsert(doc("copy.md", text.upper())))  # same text, different bytes
    near_text = text.replace("règle numéro 7 ", "règle numéro 7bis ")
    await pipeline.process_event(upsert(doc("near.md", near_text)))
    by = {d.source_id: d for d in await services.metadata.list_documents()}
    assert "duplicate_of" not in by["orig.md"].metadata
    assert by["copy.md"].metadata["duplicate_of"] == str(by["orig.md"].id)
    assert by["copy.md"].metadata["duplicate_kind"] == "exact"
    assert by["near.md"].metadata["duplicate_kind"] in ("near", "exact")
    assert all(services.vector_index.for_document(d.id) for d in by.values())  # still indexed
    # a new version of the same source is not its own duplicate
    await pipeline.process_event(upsert(doc("orig.md", text + "\n\nAjout.", version="2")))
    v2 = await services.metadata.get_document_by_source("fake", "orig.md")
    assert v2.metadata.get("duplicate_of") != str(by["orig.md"].id)  # never flagged against itself


async def test_duplicates_known_from_previous_runs_are_loaded_from_the_store():
    services, pipeline, _ = build()
    text = "# R\n\n" + " ".join(f"Phrase {i} du règlement intérieur." for i in range(60))
    await pipeline.process_event(upsert(doc("orig.md", text)))
    fresh = IngestionPipeline(services)  # e.g. after a restart
    fresh.retry_backoff_s = 0
    await fresh.process_event(upsert(doc("copy.md", text)))
    copy = await services.metadata.get_document_by_source("fake", "copy.md")
    assert copy.metadata["duplicate_kind"] == "exact"


async def test_enrichment_feeds_embeddings_and_failures_do_not_block_ingestion():
    cfg = settings()
    cfg = cfg.model_copy(update={"enrichment": EnrichmentConfig(contextual_retrieval=True, hypothetical_questions=1)})

    def handler(prompt: str) -> str:
        if "UNE seule phrase" in prompt:
            return "Contexte : règles de congés."
        return '{"questions": ["Combien de jours de congés ?"]}'

    llm = FakeLLM(handler)
    services = make_services(cfg, llm=llm)
    pipeline = IngestionPipeline(services)
    await pipeline.process_event(upsert(doc()))
    [rec] = await services.metadata.list_documents()
    chunks = await services.metadata.get_document_chunks(rec.id)
    kinds = sorted({c.kind for c in chunks})
    assert kinds == ["chunk", "question"]
    main = [c for c in chunks if c.kind == "chunk"]
    assert all(c.embedding_text.startswith("Contexte : règles") for c in main)
    q = next(c for c in chunks if c.kind == "question")
    assert q.parent_id in {c.id for c in main}
    embedded = [t for call in services.embedder.calls for t in call]
    assert any(t.startswith("Contexte :") for t in embedded) and "Combien de jours de congés ?" in embedded
    assert {r.kind for r in services.vector_index.for_document(rec.id)} == {"chunk", "question"}

    def boom(prompt: str) -> str:
        raise RuntimeError("llm down")

    services2 = make_services(cfg, llm=FakeLLM(boom))
    p2 = IngestionPipeline(services2)
    assert await p2.process_event(upsert(doc())) == "upserted"
    assert await services2.metadata.list_failures() == []
