from uuid import uuid4

from ragkit.core.models import RetrievedChunk
from ragkit.generation.citations import extract_citations, format_sources, sources_as_citations


def chunks(n=3):
    return [
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            score=1.0,
            content=f"Contenu   du\nchunk {i}",
            title=f"Doc {i}",
            url=f"http://x/{i}",
            version="2",
            section_path="A > B",
            page=i,
        )
        for i in range(1, n + 1)
    ]


def test_valid_citations_ordered_by_first_appearance_with_snippet():
    cs = chunks()
    report = extract_citations("Fait A [2]. Fait B [1]. Encore A [2].", cs)
    assert [c.index for c in report.citations] == [2, 1]
    c = report.citations[0]
    assert c.chunk_id == cs[1].chunk_id and c.document_id == cs[1].document_id
    assert (c.title, c.url, c.version, c.section_path, c.page) == (
        "Doc 2",
        "http://x/2",
        "2",
        "A > B",
        2,
    )
    assert c.snippet == "Contenu du chunk 2"
    assert report.text == "Fait A [2]. Fait B [1]. Encore A [2]."
    assert report.invalid_indices == []


def test_group_formats_are_parsed():
    report = extract_citations("X [1, 2] Y [3][1] Z [1;3]", chunks())
    assert [c.index for c in report.citations] == [1, 2, 3]
    assert report.text == "X [1][2] Y [3][1] Z [1][3]"


def test_invalid_indices_are_stripped_and_flagged():
    report = extract_citations("Vrai [1]. Inventé [7]. Mixte [2, 9]. Zéro [0].", chunks())
    assert [c.index for c in report.citations] == [1, 2]
    assert report.invalid_indices == [7, 9, 0]
    assert report.text == "Vrai [1]. Inventé. Mixte [2]. Zéro."


def test_answer_without_citation():
    report = extract_citations("Pas de source ici, et [12345] n'est pas une citation.", chunks())
    assert not report.has_valid and report.invalid_indices == []
    assert "[12345]" in report.text


def test_range_and_unstripped_mode():
    report = extract_citations("Voir [1-3] et [8].", chunks(), strip_invalid=False)
    assert [c.index for c in report.citations] == [1, 2, 3]
    assert report.text == "Voir [1-3] et [8]."
    assert report.invalid_indices == [8]


def test_segment_mode_keeps_whitespace():
    assert extract_citations(" Phrase [9]. ", chunks(), strip=False).text == " Phrase. "


def test_sources_helpers():
    cs = chunks(2)
    cits = sources_as_citations(cs)
    assert [c.index for c in cits] == [1, 2]
    text = format_sources(cits, header="Sources :")
    assert text.splitlines()[0] == "Sources :"
    assert "[1] Doc 1 — 2 — A > B — http://x/1" in text
