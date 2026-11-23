import re

from ragkit.core.config import ComponentConfig
from ragkit.core.models import Block, BlockType, DocumentRecord, ParsedDocument
from ragkit.core.registry import create
from ragkit.core.tokens import count_tokens
from ragkit.ingestion.chunkers.fixed import FixedChunker
from ragkit.ingestion.chunkers.structured import StructuredChunker
from ragkit.ingestion.parsers._markdown import (
    build_parsed,
    make_table,
    parse_markdown,
    parse_table,
)

SENTENCE = "Le salarié doit déposer sa demande de congés auprès de son responsable hiérarchique. "


def doc_record(title: str = "Politique RH") -> DocumentRecord:
    return DocumentRecord(
        source_system="t", source_id="1", title=title, content_hash="h", raw_object_key="k"
    )


def paragraph(n_sentences: int, tag: str = "") -> str:
    return " ".join(f"{SENTENCE.strip()} {tag}{i}." for i in range(n_sentences))


def parsed_from_markdown(md: str) -> ParsedDocument:
    return build_parsed(parse_markdown(md))


async def chunk(md: str, **options):
    return await StructuredChunker(**options).chunk(doc_record(), parsed_from_markdown(md))


async def test_prefix_section_path_and_sequential_index():
    md = f"# Politique RH\n\n## Congés\n\n### Délais\n\n{paragraph(8)}\n\n## Télétravail\n\n{paragraph(8)}\n"
    chunks = await chunk(md, target_tokens=120, min_tokens=40, max_tokens=200, overlap_tokens=0)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    delais = next(c for c in chunks if c.section_path and c.section_path.endswith("Délais"))
    assert delais.section_path == "Politique RH > Congés > Délais"
    # spec: f"{title} | {section_path}\n\n" (a leading H1 equal to the title is not repeated)
    assert delais.content.startswith("Politique RH | Congés > Délais\n\n")
    for c in chunks:
        assert c.token_count == count_tokens(c.content) and c.kind == "chunk"


async def test_prefix_exact_format_when_title_differs():
    md = "# Chapitre A\n\n## Partie 1\n\n" + paragraph(3)
    [c] = await chunk(md)
    assert c.content.startswith("Politique RH | Chapitre A > Partie 1\n\n")
    [c2] = await StructuredChunker(prefix_with_title=False).chunk(doc_record(), parsed_from_markdown(md))
    assert c2.content.startswith("Le salarié") and c2.section_path == "Chapitre A > Partie 1"


async def test_token_bounds_with_long_paragraphs():
    md = "# Doc\n\n## S1\n\n" + paragraph(120) + "\n\n## S2\n\n" + "mot " * 3000
    chunks = await chunk(md, target_tokens=200, min_tokens=60, max_tokens=300, overlap_tokens=30)
    assert len(chunks) > 8
    assert all(c.token_count <= 300 for c in chunks), [c.token_count for c in chunks]
    # no chunk but the last of a section is tiny
    small = [c for c in chunks if c.token_count < 60]
    assert len(small) <= 2


async def test_tables_are_never_split_and_oversized_tables_repeat_header():
    small = make_table(["Type", "Jours"], [[f"T{i}", str(i)] for i in range(6)])
    rows = [[f"Ligne {i}", f"valeur {i}", "x" * 30] for i in range(120)]
    big = make_table(["Nom", "Valeur", "Note"], rows)
    md = f"# Doc\n\n## A\n\n{paragraph(6)}\n\n{small}\n\n{paragraph(6)}\n\n## B\n\n{big}\n"
    chunks = await chunk(md, target_tokens=150, min_tokens=40, max_tokens=250, overlap_tokens=20)
    # small table fully inside one chunk
    holder = [c for c in chunks if "| T0 |" in c.content]
    assert len(holder) == 1 and "| T5 |" in holder[0].content
    # oversized table: split by rows, header repeated in each piece, no row lost or duplicated
    pieces = [c for c in chunks if "| Nom | Valeur | Note |" in c.content]
    assert len(pieces) > 2
    seen_rows = []
    for c in pieces:
        header, body = parse_table(c.content[c.content.index("| Nom"):])
        assert header == ["Nom", "Valeur", "Note"]
        seen_rows.extend(r[0] for r in body)
        assert c.token_count <= 250
    assert seen_rows == [r[0] for r in rows]


async def test_numbered_list_never_split():
    items = "\n".join(f"{i}. Étape numéro {i} : vérifier les pièces justificatives du dossier." for i in range(1, 16))
    md = f"# Doc\n\n## Procédure\n\n{paragraph(10)}\n\n{items}\n\n{paragraph(10)}\n"
    chunks = await chunk(md, target_tokens=150, min_tokens=40, max_tokens=400, overlap_tokens=0)
    holders = [c for c in chunks if "Étape numéro 1 :" in c.content]
    assert len(holders) == 1
    assert "Étape numéro 15 :" in holders[0].content


async def test_oversized_numbered_list_splits_at_item_boundaries():
    items = "\n".join(f"{i}. " + "mot " * 40 for i in range(1, 30))
    chunks = await chunk(f"# Doc\n\n{items}\n", target_tokens=150, min_tokens=40, max_tokens=250)
    assert all(c.token_count <= 250 for c in chunks)
    for c in chunks:
        body = c.content.split("\n\n", 1)[-1]
        assert re.match(r"^\d+\. ", body)  # every chunk starts on an item


async def test_each_faq_pair_is_its_own_chunk():
    qa = "\n\n".join(f"Q: Question numéro {i} ?\nR: Réponse courte {i}." for i in range(5))
    md = f"# FAQ\n\n## Congés\n\n{paragraph(4)}\n\n{qa}\n\n## Autres\n\n{paragraph(4)}"
    chunks = await chunk(md)
    faq = [c for c in chunks if "block_types" in c.metadata and c.metadata["block_types"] == ["qa"]]
    assert len(faq) == 5
    for i, c in enumerate(faq):
        assert f"Question numéro {i} ?" in c.content and f"Réponse courte {i}." in c.content
        assert c.content.count("Q:") == 1
    assert not any("qa" in c.metadata["block_types"] and len(c.metadata["block_types"]) > 1 for c in chunks)


async def test_overlap_by_trailing_sentences():
    md = "# Doc\n\n## S\n\n" + paragraph(60)
    chunks = await chunk(md, target_tokens=150, min_tokens=50, max_tokens=300, overlap_tokens=40)
    assert len(chunks) >= 3
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        last_sentence = re.split(r"(?<=\.)\s+", prev.content.strip())[-1]
        assert last_sentence in nxt.content, "next chunk must start with trailing sentences of previous"
    no_overlap = await chunk(md, target_tokens=150, min_tokens=50, max_tokens=300, overlap_tokens=0)
    for prev, nxt in zip(no_overlap, no_overlap[1:], strict=False):
        last_sentence = re.split(r"(?<=\.)\s+", prev.content.strip())[-1]
        assert last_sentence not in nxt.content


async def test_small_sections_are_merged_but_keep_their_heading():
    md = "# Doc\n\n## A\n\nPetit texte A.\n\n## B\n\nPetit texte B.\n\n## C\n\nPetit texte C."
    chunks = await chunk(md, min_tokens=80)
    assert len(chunks) == 1
    c = chunks[0]
    assert "Petit texte A." in c.content and "## B" in c.content and "## C" in c.content
    assert c.section_path == "Doc"  # common ancestor of the merged sections


async def test_large_sections_do_not_merge_across_hierarchy():
    md = f"# Doc\n\n## A\n\n{paragraph(14)}\n\n## B\n\n{paragraph(14)}"
    chunks = await chunk(md, target_tokens=200, min_tokens=60, max_tokens=300, overlap_tokens=0)
    assert {c.section_path for c in chunks} == {"Doc > A", "Doc > B"}
    for c in chunks:
        assert ("A" in c.section_path.split(" > ")) != ("B" in c.section_path.split(" > "))


async def test_pages_come_from_first_block():
    blocks = [
        Block(type=BlockType.HEADING, text="Intro", level=1, page=1),
        Block(type=BlockType.PARAGRAPH, text=paragraph(5), page=3),
        Block(type=BlockType.PARAGRAPH, text=paragraph(5), page=4),
    ]
    [c] = await StructuredChunker().chunk(doc_record(), build_parsed(blocks))
    assert c.page == 3


async def test_empty_document_and_markdown_only_input():
    assert await StructuredChunker().chunk(doc_record(), ParsedDocument(markdown="")) == []
    parsed = ParsedDocument(markdown="# T\n\nUn paragraphe suffisamment simple.")
    [c] = await StructuredChunker().chunk(doc_record(), parsed)
    assert "Un paragraphe" in c.content and c.section_path == "T"


async def test_oversized_faq_answer_is_split_repeating_the_question():
    answer = " ".join(f"Phrase de réponse numéro {i} détaillant la procédure." for i in range(80))
    chunks = await chunk(f"# FAQ\n\nQ: Comment faire ?\nR: {answer}", target_tokens=150, min_tokens=40, max_tokens=250)
    assert len(chunks) > 1
    assert all("Q: Comment faire ?" in c.content and c.token_count <= 250 for c in chunks)


async def test_fixed_chunker_baseline_and_registry():
    text = "# Titre\n\n" + paragraph(80)
    parsed = ParsedDocument(markdown=text)
    chunks = await FixedChunker(target_tokens=100, overlap_tokens=20).chunk(doc_record(), parsed)
    assert len(chunks) > 3 and all(c.token_count <= 110 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].section_path is None
    words = text.split()
    assert all(w in " ".join(c.content for c in chunks) for w in words[::25])
    # same options dict can be fed to both chunkers (A/B)
    opts = {"target_tokens": 100, "min_tokens": 20, "max_tokens": 200, "overlap_tokens": 10}
    for kind in ("fixed", "structured"):
        c = create("chunker", ComponentConfig(type=kind, options=opts))
        assert await c.chunk(doc_record(), parsed)
