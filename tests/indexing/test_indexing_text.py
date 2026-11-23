import pytest

from ragkit.indexing.text import (
    Analyzer,
    SynonymMap,
    code_like_tokens,
    fold,
    stem_fr,
)


def test_fold_accents_ligatures_and_case():
    assert fold("Électricité Œuvre Ça") == "electricite oeuvre ca"
    assert fold("l’été") == "l'ete"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("L'électricité d'installation", ["electricit", "installation"]),
        ("qu'il lorsqu'on aujourd'hui", ["aujourdhui"]),
        ("c'est l'ISO", ["iso"]),
        ("Les documents validés", ["document", "valid"]),
        ("", []),
        ("   ... --- ", []),
    ],
)
def test_tokens(text, expected):
    assert Analyzer("fr").tokens(text) == expected


def test_codes_are_kept_whole_and_split():
    toks = Analyzer("fr").tokens("Voir ISO-27001, la procédure PRC-042 et la version v3.2.")
    for t in ("iso-27001", "iso", "27001", "prc-042", "prc", "042", "v3.2", "v3"):
        assert t in toks
    assert "la" not in toks and "voir" in toks
    assert Analyzer("fr").tokens("fin de phrase.") == ["fin", "phras"]  # trailing dot is not a code
    assert Analyzer("fr").tokens("ref_12") == ["ref_12", "ref", "12"]


@pytest.mark.parametrize(
    "a,b",
    [
        ("document", "documents"),
        ("validé", "validée"),
        ("validé", "validées"),
        ("annuel", "annuelle"),
        ("actif", "active"),
        ("journal", "journaux"),
        ("bureau", "bureaux"),
        ("règle", "règles"),
    ],
)
def test_stemmer_conflates(a, b):
    an = Analyzer("fr")
    assert an.tokens(a) == an.tokens(b)


@pytest.mark.parametrize(
    "a,b", [("politique", "police"), ("table", "tableau"), ("bus", "bu"), ("RH", "rhum")]
)
def test_stemmer_is_conservative(a, b):
    an = Analyzer("fr")
    assert an.tokens(a) != an.tokens(b)


def test_stem_only_touches_plain_words():
    assert stem_fr("rh") == "rh" and stem_fr("v3") == "v3" and stem_fr("27001") == "27001"


def test_language_modes():
    assert Analyzer("en").tokens("the policies are updated") == ["policy", "updated"]
    assert Analyzer("none").tokens("Les Documents") == ["les", "documents"]
    assert Analyzer("en").tokens("the rules") == ["rule"]
    assert Analyzer("fr-FR").language == "fr"


def test_synonyms_inline_glossary_and_yaml(tmp_path):
    syn = SynonymMap.load({"RH": ["Ressources Humaines", "DRH"], "sso": "single sign-on"})
    an = Analyzer("fr", synonyms=syn)
    assert "ressourc" in an.query_terms("la politique RH")
    assert an.query_terms("rh", expand=False) == ["rh"]
    # equivalence is symmetric and works for phrases
    assert "rh" in an.query_terms("ressources humaines")
    assert syn.variants("politique RH") == ['politique "Ressources Humaines"', "politique DRH"]
    assert "rh, ressources humaines, drh" in syn.solr_rules()

    path = tmp_path / "glossary.yaml"
    path.write_text("synonyms:\n  - [kyc, know your customer]\n  - [ci, intégration continue]\n")
    assert "know" in Analyzer("fr", synonyms=str(path)).query_terms("KYC")
    path.write_text("AI: Intelligence artificielle\n")
    assert SynonymMap.load(path).expand_terms("AI") == ["Intelligence artificielle"]
    assert not SynonymMap.load(None) and not SynonymMap.load({})


def test_code_like_tokens():
    assert code_like_tokens("voir PRC-042 et ISO-27001 v3.2 ISO27001 rien du tout") == [
        "PRC-042",
        "ISO-27001",
        "v3.2",
        "ISO27001",
    ]
    assert code_like_tokens("politique de congés") == []
