import io
from email.message import EmailMessage

import pytest

from ragkit.core.config import ComponentConfig
from ragkit.core.errors import IngestionError
from ragkit.core.interfaces import Parser
from ragkit.core.models import BlockType, ParsedDocument
from ragkit.core.registry import create, resolve
from ragkit.ingestion.parsers._markdown import (
    assign_heading_paths,
    blocks_to_markdown,
    make_table,
    parse_table,
)
from ragkit.ingestion.parsers.auto import AutoParser, detect_kind
from ragkit.ingestion.testing import make_pdf

MD = """# Guide RH

Intro avec **gras**.

## Congés

1. Remplir le formulaire
2. Envoyer au manager
3. Attendre la validation

- point a
- point b

| Type | Jours |
|---|---|
| CP | 25 |
| RTT | 10 |

```python
x = 1

y = 2
```

### FAQ

Q: Combien de jours ?
R: 25 jours.

**Question** Comment poser ?
**Réponse** Via le portail.
"""


def assert_consistent(doc: ParsedDocument) -> None:
    """Blocks and markdown agree; heading paths follow the heading hierarchy."""
    assert doc.markdown == blocks_to_markdown(doc.blocks)
    assert [b.heading_path for b in doc.blocks] == [b.heading_path for b in assign_heading_paths(doc.blocks)]
    for b in doc.blocks:
        assert b.text.strip()
        if b.type is BlockType.HEADING:
            assert b.level and 1 <= b.level <= 6 and b.heading_path[-1] == b.text


async def test_registered_parsers_follow_the_interface():
    for name in ["auto", "markdown", "html", "pdf", "docx", "pptx", "xlsx", "csv", "email", "ocr", "docling"]:
        cls = resolve("parser", name)
        assert issubclass(cls, Parser)
    parser = create("parser", ComponentConfig(type="auto", options={"prefer_docling": False, "ocr": "none"}))
    assert isinstance(parser, Parser) and parser.supports("application/x-whatever")


async def test_markdown_structure():
    doc = await AutoParser().parse(MD.encode(), "text/markdown", "guide.md")
    assert_consistent(doc)
    kinds = [b.type for b in doc.blocks]
    assert kinds.count(BlockType.HEADING) == 3
    assert doc.title == "Guide RH"
    lists = [b for b in doc.blocks if b.type is BlockType.LIST]
    assert len(lists) == 2 and lists[0].text.startswith("1. Remplir")
    assert lists[0].text.count("\n") == 2  # numbered list kept in one block
    table = next(b for b in doc.blocks if b.type is BlockType.TABLE)
    assert parse_table(table.text) == (["Type", "Jours"], [["CP", "25"], ["RTT", "10"]])
    code = next(b for b in doc.blocks if b.type is BlockType.CODE)
    assert "y = 2" in code.text and "x = 1" in code.text  # blank line inside fence kept
    qa = [b for b in doc.blocks if b.type is BlockType.QA]
    assert [q.text for q in qa] == [
        "Q: Combien de jours ?\nR: 25 jours.",
        "Q: Comment poser ?\nR: Via le portail.",
    ]
    assert qa[0].heading_path == ["Guide RH", "Congés", "FAQ"]
    assert doc.blocks[1].heading_path == ["Guide RH"]


async def test_markdown_plain_text_and_encodings():
    doc = await AutoParser().parse("Café à Noël\n\nDeuxième paragraphe".encode("cp1252"), "text/plain", "n.txt")
    assert "Café à Noël" in doc.markdown and len(doc.blocks) == 2
    assert doc.title == "n"


async def test_html_strips_boilerplate_and_keeps_structure():
    html = """<html lang="fr"><head><title>Politique de congés</title><style>p{}</style></head>
    <body><nav><a href="/">Accueil</a></nav><script>alert(1)</script>
    <main><h1>Congés</h1><p>Texte <strong>important</strong> et <a href="https://x.fr">lien</a>.</p>
    <h2>Étapes</h2><ol><li>Un</li><li>Deux<ul><li>sous-point</li></ul></li></ol>
    <table><thead><tr><th>Type</th><th>Jours</th></tr></thead><tbody><tr><td>CP</td><td>25</td></tr></tbody></table>
    <pre><code class="language-sh">ls -l</code></pre></main>
    <footer>© 2024 Acme</footer></body></html>"""
    doc = await AutoParser().parse(html.encode(), "text/html", "p.html")
    assert_consistent(doc)
    assert doc.title == "Politique de congés" and doc.language == "fr"
    md = doc.markdown
    assert "Accueil" not in md and "alert" not in md and "2024" not in md
    assert "# Congés" in md and "## Étapes" in md
    assert "**important**" in md and "[lien](https://x.fr)" in md
    assert "1. Un" in md and "2. Deux" in md and "  - sous-point" in md
    table = next(b for b in doc.blocks if b.type is BlockType.TABLE)
    assert parse_table(table.text)[0] == ["Type", "Jours"]
    assert "```sh\nls -l\n```" in md


async def test_html_title_falls_back_to_h1():
    doc = await AutoParser().parse(b"<body><h1>Seul titre</h1><p>x</p></body>", "text/html", None)
    assert doc.title == "Seul titre"


async def test_pdf_pages_headings_and_hyphenation():
    pdf = make_pdf(
        [
            ["Manuel Interne", "1 Introduction", "Ce document décrit la procé-", "dure de congés.",
             "1.2 Délais", "Le délai est de 5 jours.", "- premier point", "- second point", "Page 1"],
            ["Manuel Interne", "RÈGLES GÉNÉRALES", "Texte de la page deux.", "Page 2"],
            ["Manuel Interne", "Texte de la page trois.", "Page 3"],
        ]
    )
    doc = await AutoParser().parse(pdf, "application/pdf", "m.pdf")
    assert doc.page_count == 3
    heads = [(b.text, b.level, b.page) for b in doc.blocks if b.type is BlockType.HEADING]
    assert heads == [("1 Introduction", 1, 1), ("1.2 Délais", 2, 1), ("RÈGLES GÉNÉRALES", 1, 2)]
    assert {b.page for b in doc.blocks} == {1, 2, 3}
    delais = next(b for b in doc.blocks if b.text.startswith("Le délai"))
    assert delais.heading_path == ["1 Introduction", "1.2 Délais"]
    assert any(b.type is BlockType.LIST and "second point" in b.text for b in doc.blocks)


async def test_pdf_ocr_hook_for_scanned_pages(monkeypatch):
    import ragkit.ingestion.parsers.ocr as ocr

    calls = []
    monkeypatch.setattr(ocr, "ocr_pdf_page", lambda content, page, **kw: calls.append(page) or "Texte reconnu par OCR")
    pdf = make_pdf([[""], ["Une page avec assez de texte pour ne pas passer par OCR."]])
    doc = await AutoParser(ocr="tesseract").parse(pdf, "application/pdf", "scan.pdf")
    assert calls == [1]
    assert doc.blocks[0].page == 1 and "OCR" in doc.blocks[0].text
    assert doc.metadata["ocr_pages"] == [1]
    # ocr none: no OCR attempted
    calls.clear()
    await AutoParser().parse(pdf, "application/pdf", "scan.pdf")
    assert calls == []


async def test_docx_headings_lists_tables():
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("Politique", level=1)
    d.add_paragraph("Introduction du document.")
    d.add_heading("Étapes", level=2)
    d.add_paragraph("Première étape", style="List Number")
    d.add_paragraph("Deuxième étape", style="List Number")
    d.add_paragraph("Un point", style="List Bullet")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Type", "Jours"
    t.cell(1, 0).text, t.cell(1, 1).text = "CP", "25"
    d.add_paragraph("Q: Pourquoi ?")
    d.add_paragraph("R: Parce que.")
    buf = io.BytesIO()
    d.save(buf)
    doc = await AutoParser().parse(buf.getvalue(), "", "p.docx")
    assert_consistent(doc)
    assert doc.title == "Politique"
    heads = [(b.text, b.level) for b in doc.blocks if b.type is BlockType.HEADING]
    assert heads == [("Politique", 1), ("Étapes", 2)]
    lists = [b.text for b in doc.blocks if b.type is BlockType.LIST]
    assert lists[0].startswith("1. Première étape\n2. Deuxième étape")
    assert lists[1] == "- Un point"
    table = next(b for b in doc.blocks if b.type is BlockType.TABLE)
    assert parse_table(table.text) == (["Type", "Jours"], [["CP", "25"]])
    assert any(b.type is BlockType.QA for b in doc.blocks)


async def test_pptx_slides_are_sections():
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Objectifs"
    s1.placeholders[1].text_frame.text = "Réduire les délais"
    s1.placeholders[1].text_frame.add_paragraph().text = "Former les équipes"
    s1.notes_slide.notes_text_frame.text = "Penser à citer le budget"
    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Planning"
    buf = io.BytesIO()
    prs.save(buf)
    doc = await AutoParser().parse(buf.getvalue(), "application/octet-stream", "d.pptx")
    assert_consistent(doc)
    assert doc.page_count == 2
    heads = [(b.text, b.page) for b in doc.blocks if b.type is BlockType.HEADING]
    assert heads == [("Objectifs", 1), ("Planning", 2)]
    lst = next(b for b in doc.blocks if b.type is BlockType.LIST)
    assert "- Réduire les délais" in lst.text and lst.heading_path == ["Objectifs"]
    assert any("Notes : Penser" in b.text for b in doc.blocks)


async def test_xlsx_sheets_split_by_row_groups_with_repeated_header():
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Tarifs"
    ws.append(["Produit", "Prix"])
    for i in range(25):
        ws.append([f"P{i}", i * 1.5])
    ws2 = wb.create_sheet("Notes")
    ws2.append(["Note"])
    ws2.append(["a | b"])
    buf = io.BytesIO()
    wb.save(buf)
    from ragkit.ingestion.parsers.xlsx import XlsxParser

    doc = await XlsxParser(rows_per_table=10).parse(buf.getvalue(), "", "t.xlsx")
    assert_consistent(doc)
    tarifs = [b for b in doc.blocks if b.type is BlockType.TABLE and b.heading_path == ["Tarifs"]]
    assert len(tarifs) == 3  # 25 rows -> 10 + 10 + 5
    assert all(parse_table(b.text)[0] == ["Produit", "Prix"] for b in tarifs)
    assert len(parse_table(tarifs[2].text)[1]) == 5
    assert "P24 | 36" in tarifs[2].text
    assert [b.text for b in doc.blocks if b.type is BlockType.HEADING] == ["Tarifs", "Notes"]
    assert "a \\| b" in doc.markdown  # pipes escaped


async def test_csv_semicolon_and_encoding():
    data = "nom;ville\nÉlodie;Lyon\nJean;Paris\n".encode("cp1252")
    doc = await AutoParser().parse(data, "text/csv", "contacts.csv")
    assert_consistent(doc)
    table = next(b for b in doc.blocks if b.type is BlockType.TABLE)
    assert parse_table(table.text) == (["nom", "ville"], [["Élodie", "Lyon"], ["Jean", "Paris"]])
    assert doc.title == "contacts"


async def test_email_headers_body_quotes_and_signature():
    msg = EmailMessage()
    msg["From"] = "Alice <alice@acme.fr>"
    msg["To"] = "bob@acme.fr"
    msg["Subject"] = "Procédure de remboursement"
    msg["Date"] = "Mon, 04 Mar 2024 10:00:00 +0100"
    msg.set_content(
        "Bonjour Bob,\n\nVoici la procédure : envoyer la facture avant le 5.\n\n"
        "Cordialement,\nAlice\nDirection financière\n\n"
        "Le 3 mars 2024 à 09:00, Bob a écrit :\n> Peux-tu me rappeler la procédure ?\n"
    )
    doc = await AutoParser().parse(msg.as_bytes(), "message/rfc822", "m.eml")
    assert doc.title == "Procédure de remboursement"
    assert doc.metadata["email"]["from"].startswith("Alice")
    assert doc.metadata["email"]["date"].startswith("2024-03-04")
    assert "envoyer la facture" in doc.markdown
    assert "Direction financière" not in doc.markdown and "Peux-tu" not in doc.markdown


async def test_email_html_only():
    msg = EmailMessage()
    msg["Subject"] = "Info"
    msg.set_content("x")
    msg.clear_content()
    msg.set_content("<html><body><h2>Annonce</h2><p>Fermeture lundi.</p></body></html>", subtype="html")
    doc = await AutoParser().parse(msg.as_bytes(), "message/rfc822", None)
    assert "## Annonce" in doc.markdown and "Fermeture lundi." in doc.markdown


async def test_auto_dispatch_and_fallbacks():
    assert detect_kind(b"", "application/pdf", None) == "pdf"
    assert detect_kind(b"", "application/octet-stream", "a.DOCX") == "docx"
    assert detect_kind(b"%PDF-1.4", None, "noext") == "pdf"
    assert detect_kind(b"<!DOCTYPE html><html>", None, None) == "html"
    assert detect_kind(b"hello", "text/plain", "data.csv") == "csv"  # extension refines text/plain
    parser = AutoParser()
    doc = await parser.parse(b"Texte brut sans type", "application/octet-stream", "weird")
    assert "Texte brut" in doc.markdown
    with pytest.raises(IngestionError):
        await parser.parse(b"\x00\x01\x02" * 100, "application/octet-stream", "blob.bin")
    with pytest.raises(IngestionError):
        await parser.parse(b"\x89PNG...", "image/png", "x.png")  # needs ocr
    with pytest.raises(IngestionError):
        await parser.parse(b"not a pdf", "application/pdf", "bad.pdf")


async def test_prefer_docling_falls_back_when_not_installed():
    parser = AutoParser(prefer_docling=True)
    doc = await parser.parse(MD.encode(), "text/markdown", "a.md")  # markdown never goes through docling
    assert doc.blocks
    pdf = make_pdf([["1 Introduction", "Du texte."]])
    doc = await parser.parse(pdf, "application/pdf", "a.pdf")  # docling missing -> pypdf
    assert doc.metadata["parser"] == "pdf"


def test_table_helpers_roundtrip():
    t = make_table(["a", "b"], [["1", "x|y"], ["2"]])
    header, rows = parse_table(t)
    assert header == ["a", "b"] and rows[0] == ["1", "x\\|y"] and rows[1] == ["2", ""]
