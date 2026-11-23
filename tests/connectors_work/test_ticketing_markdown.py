from datetime import UTC, datetime

from ragkit.connectors._markdown import (
    MarkdownDoc,
    adf_to_markdown,
    html_to_markdown,
    md_table,
    parse_datetime,
    shift_headings,
    wiki_to_markdown,
)

ADF = {
    "type": "doc",
    "version": 1,
    "content": [
        {"type": "heading", "attrs": {"level": 1}, "content": [{"type": "text", "text": "Contexte"}]},
        {
            "type": "paragraph",
            "content": [
                {"type": "text", "text": "Le service "},
                {"type": "text", "text": "paie", "marks": [{"type": "strong"}]},
                {"type": "text", "text": " plante, voir "},
                {
                    "type": "text",
                    "text": "le runbook",
                    "marks": [{"type": "link", "attrs": {"href": "https://wiki/runbook"}}],
                },
                {"type": "hardBreak"},
                {"type": "text", "text": "kubectl", "marks": [{"type": "code"}]},
                {"type": "mention", "attrs": {"id": "1", "text": "@Alice"}},
            ],
        },
        {
            "type": "bulletList",
            "content": [
                {
                    "type": "listItem",
                    "content": [
                        {"type": "paragraph", "content": [{"type": "text", "text": "redémarrer"}]},
                        {
                            "type": "orderedList",
                            "content": [
                                {
                                    "type": "listItem",
                                    "content": [
                                        {
                                            "type": "paragraph",
                                            "content": [{"type": "text", "text": "pod api"}],
                                        }
                                    ],
                                }
                            ],
                        },
                    ],
                },
                {
                    "type": "listItem",
                    "content": [
                        {"type": "paragraph", "content": [{"type": "text", "text": "vérifier"}]}
                    ],
                },
            ],
        },
        {
            "type": "codeBlock",
            "attrs": {"language": "bash"},
            "content": [{"type": "text", "text": "kubectl rollout restart deploy/api"}],
        },
        {
            "type": "table",
            "content": [
                {
                    "type": "tableRow",
                    "content": [
                        {
                            "type": "tableHeader",
                            "content": [
                                {"type": "paragraph", "content": [{"type": "text", "text": "Env"}]}
                            ],
                        },
                        {
                            "type": "tableHeader",
                            "content": [
                                {"type": "paragraph", "content": [{"type": "text", "text": "URL"}]}
                            ],
                        },
                    ],
                },
                {
                    "type": "tableRow",
                    "content": [
                        {
                            "type": "tableCell",
                            "content": [
                                {"type": "paragraph", "content": [{"type": "text", "text": "prod"}]}
                            ],
                        },
                        {
                            "type": "tableCell",
                            "content": [
                                {"type": "paragraph", "content": [{"type": "text", "text": "a|b"}]}
                            ],
                        },
                    ],
                },
            ],
        },
        {"type": "rule"},
        {
            "type": "taskList",
            "content": [
                {
                    "type": "taskItem",
                    "attrs": {"state": "DONE"},
                    "content": [{"type": "text", "text": "fait"}],
                }
            ],
        },
    ],
}


def test_adf_to_markdown_structure():
    md = adf_to_markdown(ADF, heading_offset=1)
    assert "## Contexte" in md
    assert "Le service **paie** plante, voir [le runbook](https://wiki/runbook)" in md
    assert "`kubectl`@Alice" in md
    assert "- redémarrer\n  1. pod api\n- vérifier" in md
    assert "```bash\nkubectl rollout restart deploy/api\n```" in md
    assert "| Env | URL |\n| --- | --- |\n| prod | a\\|b |" in md
    assert "\n---\n" in md
    assert "- [x] fait" in md


def test_adf_empty_and_plain_string():
    assert adf_to_markdown(None) == ""
    assert adf_to_markdown("already text") == "already text"


def test_heading_offset_is_capped():
    node = {"type": "doc", "content": [{"type": "heading", "attrs": {"level": 5}, "content": []}]}
    assert adf_to_markdown(node, heading_offset=3).startswith("######")


def test_wiki_to_markdown():
    wiki = "h1. Titre\n\nTexte\n\n{code:java}\nint a = 1;\n{code}\n\nh3. Sous-titre"
    md = wiki_to_markdown(wiki, heading_offset=2)
    assert "### Titre" in md and "##### Sous-titre" in md
    assert "```\nint a = 1;\n```" in md


def test_html_to_markdown_and_offset():
    md = html_to_markdown(
        "<h1>Reset</h1><p>Go to <a href='https://x'>portal</a>.</p><ul><li>a</li></ul>"
        "<table><tr><th>k</th></tr><tr><td>v</td></tr></table>",
        heading_offset=1,
    )
    assert "## Reset" in md
    assert "[portal](https://x)" in md
    assert "- a" in md
    assert "| k |" in md
    assert html_to_markdown(None) == ""


def test_shift_headings_skips_code_fences():
    md = "# a\n```\n# not a heading\n```\n## b"
    assert shift_headings(md, 1) == "## a\n```\n# not a heading\n```\n### b"


def test_md_table_skips_empty_rows_and_escapes():
    assert md_table([("a", ""), ("b", None)]) == ""
    table = md_table([("Étiquettes", ["x", "y"]), ("Note", "l1\nl2 | z")])
    assert "| Étiquettes | x, y |" in table
    assert "| Note | l1 l2 \\| z |" in table


def test_markdown_doc_drops_empty_sections():
    doc = MarkdownDoc("KEY-1 Titre").table({"k": "v"}).section("Vide", "  ").section("Corps", "texte")
    out = doc.render()
    assert out.startswith("# KEY-1 Titre\n\n| Champ | Valeur |")
    assert "## Corps\n\ntexte" in out and "Vide" not in out


def test_parse_datetime_variants():
    assert parse_datetime("2026-11-20T10:15:30.000+0100") == datetime(2026, 11, 20, 9, 15, 30, tzinfo=UTC)
    assert parse_datetime("2026-11-20 10:15:30") == datetime(2026, 11, 20, 10, 15, 30, tzinfo=UTC)
    assert parse_datetime("1700000000.5").year == 2023
    assert parse_datetime(1700000000000).year == 2023
    assert parse_datetime("nope") is None and parse_datetime(None) is None
