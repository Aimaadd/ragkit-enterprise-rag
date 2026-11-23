import json

from ragkit.core.config import EnrichmentConfig, Settings
from ragkit.core.models import Chunk, DocumentRecord, ParsedDocument
from ragkit.ingestion.chunkers.structured import StructuredChunker
from ragkit.ingestion.enrichment import Enricher, detect_pii, mask_pii, parse_json_loose
from ragkit.ingestion.testing import FakeLLM, make_services


def record() -> DocumentRecord:
    return DocumentRecord(source_system="t", source_id="1", title="Politique RH", content_hash="h", raw_object_key="k")


def make_chunks(doc: DocumentRecord, n: int = 3) -> list[Chunk]:
    return [
        Chunk(document_id=doc.id, chunk_index=i, content=f"Politique RH | Congés\n\nContenu du chunk {i}.",
              section_path="Congés", token_count=12)
        for i in range(n)
    ]


def enricher(llm: FakeLLM, **cfg) -> Enricher:
    services = make_services(Settings(enrichment=EnrichmentConfig(**cfg)), llm=llm)
    return Enricher(services)


def handler(prompt: str) -> str:
    if "UNE seule phrase" in prompt:
        return "Ce passage détaille les règles de congés."
    if "objet JSON" in prompt:
        return '```json\n{"questions": ["Combien de jours ?", "Qui valide ?", "Extra"], "entities": ["RH", {"text": "DSI"}], "keywords": ["congés"]}\n```'
    if "Fusionne" in prompt:
        return "Résumé final."
    if "Résume" in prompt:
        return "Résumé partiel."
    return ""


def test_parse_json_loose():
    assert parse_json_loose('Voici : {"a": [1, 2]} merci') == {"a": [1, 2]}
    assert parse_json_loose('```json\n["x"]\n```') == ["x"]
    assert parse_json_loose("pas de json") is None
    assert parse_json_loose('{"a": ') is None
    assert parse_json_loose("") is None


def test_pii_detection_and_masking():
    text = "Contact jean.dupont@acme.fr, tel 06 12 34 56 78 ou +33 1 23 45 67 89, IBAN FR76 3000 6000 0112 3456 7890 189, carte 4111 1111 1111 1111, réf 1234 5678."
    counts = detect_pii(text)
    assert counts == {"email": 1, "iban": 1, "card": 1, "phone": 2}
    masked = mask_pii(text)
    for secret in ("jean.dupont", "06 12", "FR76", "4111"):
        assert secret not in masked
    assert "[EMAIL]" in masked and "[TEL]" in masked and "[IBAN]" in masked and "[CARTE]" in masked
    assert "1234 5678" in masked  # not a card (Luhn / length)


async def test_nothing_enabled_is_a_noop():
    llm = FakeLLM(handler)
    doc = record()
    chunks = make_chunks(doc)
    out = await enricher(llm).enrich(doc, ParsedDocument(markdown="x"), chunks)
    assert out is chunks and llm.prompts == []


async def test_contextual_retrieval_sets_embedding_text_and_caches_by_content():
    llm = FakeLLM(handler)
    e = enricher(llm, contextual_retrieval=True)
    doc = record()
    chunks = make_chunks(doc)
    await e.enrich(doc, ParsedDocument(markdown="# Doc\n\ntexte"), chunks)
    assert len(llm.prompts) == 3
    for c in chunks:
        assert c.embedding_text == f"Ce passage détaille les règles de congés.\n\n{c.content}"
        assert c.text_for_embedding() == c.embedding_text
        assert c.content.startswith("Politique RH")  # LLM text never replaces content
    # same content again (reindex): served from cache
    await e.enrich(doc, ParsedDocument(markdown="x"), make_chunks(doc))
    assert len(llm.prompts) == 3
    # cache can be seeded from stored chunks (reindex in a new process)
    fresh = enricher(FakeLLM(handler), contextual_retrieval=True)
    fresh.seed_cache(chunks)
    again = make_chunks(doc)
    await fresh.enrich(doc, ParsedDocument(markdown="x"), again)
    assert fresh.llm.prompts == [] and again[0].embedding_text.startswith("Ce passage")


async def test_hypothetical_questions_and_entities_one_call_per_chunk():
    llm = FakeLLM(handler)
    e = enricher(llm, hypothetical_questions=2, extract_entities=True)
    doc = record()
    chunks = make_chunks(doc, 2)
    out = await e.enrich(doc, ParsedDocument(markdown="x"), chunks)
    assert len(llm.prompts) == 2 and all(llm.json_modes)
    questions = [c for c in out if c.kind == "question"]
    assert len(questions) == 4  # capped at 2 per chunk
    assert {q.parent_id for q in questions} == {c.id for c in chunks}
    assert [c.chunk_index for c in out] == list(range(len(out)))
    assert questions[0].content == "Combien de jours ?" and questions[0].section_path == "Congés"
    assert chunks[0].metadata["entities"] == ["RH", "DSI"] and chunks[0].metadata["keywords"] == ["congés"]


async def test_document_summary_only_for_long_documents():
    doc = record()
    llm = FakeLLM(handler)
    services = make_services(
        Settings(enrichment=EnrichmentConfig(document_summary=True)), llm=llm,
        chunker=StructuredChunker(summary_min_tokens=100),
    )
    chunks = [
        Chunk(document_id=doc.id, chunk_index=i, content="mot " * 80, token_count=100) for i in range(3)
    ]
    out = await Enricher(services).enrich(doc, ParsedDocument(markdown="x"), chunks)
    summary = [c for c in out if c.kind == "summary"]
    assert len(summary) == 1 and summary[0].content == "Politique RH | Résumé\n\nRésumé partiel."
    assert summary[0].parent_id is None and summary[0].chunk_index == 3
    # below threshold: no summary
    short = make_services(
        Settings(enrichment=EnrichmentConfig(document_summary=True)), llm=FakeLLM(handler),
        chunker=StructuredChunker(summary_min_tokens=100000),
    )
    out = await Enricher(short).enrich(doc, ParsedDocument(markdown="x"), make_chunks(doc))
    assert all(c.kind == "chunk" for c in out)


async def test_llm_failures_degrade_gracefully():
    def boom(prompt: str) -> str:
        raise RuntimeError("llm down")

    llm = FakeLLM(boom)
    e = enricher(llm, contextual_retrieval=True, hypothetical_questions=2, extract_entities=True, document_summary=True)
    doc = record()
    chunks = make_chunks(doc)
    out = await e.enrich(doc, ParsedDocument(markdown="x"), chunks)
    assert out == chunks and all(c.embedding_text is None for c in out)


async def test_unparseable_json_is_ignored():
    llm = FakeLLM(lambda p: "désolé, je ne peux pas")
    e = enricher(llm, hypothetical_questions=3)
    doc = record()
    out = await e.enrich(doc, ParsedDocument(markdown="x"), make_chunks(doc))
    assert len(out) == 3 and "entities" not in out[0].metadata


async def test_pii_masking_and_detection_without_llm():
    doc = record()
    chunk = Chunk(document_id=doc.id, chunk_index=0, content="Écrire à marie@acme.fr", token_count=5)
    llm = FakeLLM(handler)
    [out] = await enricher(llm, detect_pii=True).enrich(doc, ParsedDocument(markdown="x"), [chunk])
    assert out.content == "Écrire à marie@acme.fr" and out.metadata["pii"] == {"email": 1}
    chunk2 = Chunk(document_id=doc.id, chunk_index=0, content="Écrire à marie@acme.fr", token_count=5)
    [masked] = await enricher(llm, mask_pii=True).enrich(doc, ParsedDocument(markdown="x"), [chunk2])
    assert masked.content == "Écrire à [EMAIL]" and llm.prompts == []


async def test_masked_pii_never_reaches_the_llm():
    doc = record()
    chunk = Chunk(document_id=doc.id, chunk_index=0, content="Mail marie@acme.fr", token_count=5)
    llm = FakeLLM(handler)
    await enricher(llm, mask_pii=True, contextual_retrieval=True).enrich(
        doc, ParsedDocument(markdown="x"), [chunk]
    )
    assert llm.prompts and all("marie@acme.fr" not in p for p in llm.prompts)


async def test_glossary_expansion_in_embedding_text(tmp_path):
    g = tmp_path / "g.yaml"
    g.write_text(json.dumps({"DSI": "Direction des Systèmes d'Information"}), encoding="utf-8")
    doc = record()
    chunk = Chunk(document_id=doc.id, chunk_index=0, content="Contacter la DSI", token_count=5)
    [out] = await enricher(FakeLLM(handler), glossary_path=str(g)).enrich(doc, ParsedDocument(markdown="x"), [chunk])
    assert out.metadata["acronyms"] == {"DSI": "Direction des Systèmes d'Information"}
    assert out.content == "Contacter la DSI"
    assert out.embedding_text == "Contacter la DSI\n\nDSI : Direction des Systèmes d'Information"
    # missing glossary file: logged, ignored
    chunk2 = Chunk(document_id=doc.id, chunk_index=0, content="Contacter la DSI", token_count=5)
    [ok] = await enricher(FakeLLM(handler), glossary_path="/nope.yaml").enrich(doc, ParsedDocument(markdown="x"), [chunk2])
    assert ok.embedding_text is None
