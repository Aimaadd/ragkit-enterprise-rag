import unicodedata
from uuid import uuid4

from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.ingestion.cleaning import (
    CleaningOptions,
    clean_document,
    clean_text,
    detect_language,
    fix_hyphenation,
    normalize_text,
)
from ragkit.ingestion.dedupe import DuplicateIndex, fingerprint, hamming, simhash
from ragkit.ingestion.parsers._markdown import build_parsed


def test_hyphenation_unicode_and_whitespace():
    assert fix_hyphenation("la procé-\ndure de congés") == "la procédure de congés"
    assert fix_hyphenation("peut-être Jean-\nPierre") == "peut-être Jean-\nPierre"  # capitals untouched
    decomposed = unicodedata.normalize("NFD", "café\u00a0au   lait\u200b")
    out = normalize_text(decomposed)
    assert out == "café au lait" and unicodedata.is_normalized("NFC", out)
    assert clean_text("a\r\n\r\n\r\n\r\nb  \t c") == "a\n\nb c"


def test_nested_list_indentation_is_preserved():
    assert normalize_text("- a\n  - b") == "- a\n  - b"


def test_language_detection_heuristic_and_langdetect():
    assert detect_language("Le délai de traitement des demandes est de cinq jours pour tous les salariés.") == "fr"
    assert detect_language("The processing time of the requests is five days for all employees of the company.") == "en"
    assert detect_language("ok") is None


def _page_blocks(n_pages: int) -> list[Block]:
    blocks: list[Block] = []
    for p in range(1, n_pages + 1):
        blocks.append(
            Block(
                type=BlockType.PARAGRAPH, page=p,
                text=f"Manuel Interne - Acme\nContenu unique de la page {p} avec assez de mots pour exister.\n"
                f"Document strictement confidentiel\nPage {p} sur {n_pages}",
            )
        )
    return blocks


def test_running_headers_footers_page_numbers_and_notices_removed():
    parsed = build_parsed(_page_blocks(5))
    out = clean_document(parsed)
    text = out.markdown
    assert "Manuel Interne" not in text
    assert "Page " not in text and "confidentiel" not in text.lower()
    for p in range(1, 6):
        assert f"Contenu unique de la page {p}" in text
    assert out.metadata["cleaning"]["removed_lines"] >= 15
    assert out.language == "fr"


def test_header_repeated_on_few_pages_is_kept():
    blocks = _page_blocks(2)  # only 2 pages: not enough evidence of a running header
    out = clean_document(build_parsed(blocks))
    assert "Manuel Interne" in out.markdown
    assert "Page 1 sur 2" not in out.markdown  # page numbers go regardless


def test_single_confidentiality_notice_is_kept():
    parsed = build_parsed([Block(type=BlockType.PARAGRAPH, text="Document confidentiel. Corps du texte important.")])
    assert "confidentiel" in clean_document(parsed).markdown


def test_reflow_and_block_type_handling():
    blocks = [
        Block(type=BlockType.HEADING, text="Titre", level=1),
        Block(type=BlockType.PARAGRAPH, text="une phrase coupée\nsur deux lignes et procé-\ndure"),
        Block(type=BlockType.CODE, text="```\n  indenté\n```"),
        Block(type=BlockType.TABLE, text="| a | b |\n|---|---|\n| 1 | 2 |"),
    ]
    out = clean_document(build_parsed(blocks), CleaningOptions(detect_language=False))
    assert out.blocks[1].text == "une phrase coupée sur deux lignes et procédure"
    assert out.blocks[2].text == "```\n  indenté\n```"
    assert out.blocks[3].text.count("\n") == 2
    assert out.blocks[1].heading_path == ["Titre"]
    assert out.language is None


def test_existing_language_is_kept():
    parsed = ParsedDocument(markdown="The quick brown fox.", language="de")
    assert clean_document(parsed).language == "de"


def test_exact_and_near_duplicates():
    base = " ".join(f"mot{i % 40} phrase{i}" for i in range(300))
    edited = base.replace("phrase7 ", "phrase7bis ")
    other = " ".join(f"autre{i} texte{i * 3}" for i in range(300))
    assert fingerprint(base).text_hash == fingerprint(base.upper().replace("  ", " ")).text_hash
    assert hamming(simhash(base), simhash(edited)) <= 4
    assert hamming(simhash(base), simhash(other)) > 10

    idx = DuplicateIndex()
    a, b = uuid4(), uuid4()
    idx.add(a, fingerprint(base), group=("s", "a"))
    idx.add(b, fingerprint(other), group=("s", "b"))
    exact = idx.find(fingerprint(base), group=("s", "c"))
    assert exact and exact.kind == "exact" and exact.document_id == a
    near = idx.find(fingerprint(edited), group=("s", "c"))
    assert near and near.kind == "near" and near.document_id == a and near.distance <= 4
    assert idx.find(fingerprint("rien à voir " * 50), group=("s", "c")) is None
    assert idx.find(fingerprint(base), group=("s", "a")) is None  # same source document ignored
    idx.remove(a)
    assert idx.find(fingerprint(base), group=("s", "c")) is None and len(idx) == 1


def test_near_duplicates_can_be_disabled_and_short_texts_only_match_exactly():
    idx = DuplicateIndex(near=False)
    d = uuid4()
    base = " ".join(f"w{i}" for i in range(200))
    idx.add(d, fingerprint(base))
    assert idx.find(fingerprint(base + " x")) is None
    short = DuplicateIndex()
    short.add(d, fingerprint("deux mots"))
    assert short.find(fingerprint("deux mots")).kind == "exact"
    assert short.find(fingerprint("deux motos")) is None
