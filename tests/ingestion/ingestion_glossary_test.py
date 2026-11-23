import pytest

from ragkit.core.errors import ConfigError
from ragkit.ingestion.glossary import Glossary


def test_yaml_mapping_and_expand(tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text(
        "DSI: Direction des Systèmes d'Information\n"
        "RTT: {expansion: Réduction du Temps de Travail, synonyms: [jours de repos]}\n"
        "note de frais: remboursement des dépenses professionnelles\n",
        encoding="utf-8",
    )
    g = Glossary.load(p)
    assert len(g) == 3
    q = "Contacter la DSI pour mes RTT"
    out = g.expand(q)
    assert out.startswith(q)
    assert "Direction des Systèmes d'Information" in out and "Réduction du Temps de Travail" in out
    assert g.expand("une note de frais svp").endswith("remboursement des dépenses professionnelles")
    assert g.synonyms()[1] == ["RTT", "Réduction du Temps de Travail", "jours de repos"]
    assert "rtt, réduction du temps de travail, jours de repos" in g.to_solr_synonyms()


def test_acronyms_are_case_sensitive_and_word_bounded():
    g = Glossary.from_data({"DSI": "Direction SI", "RH": "Ressources Humaines"})
    assert g.expand("la dsi") == "la dsi"  # lower case: not the acronym
    assert g.expand("DSIs et CRH") == "DSIs et CRH"  # inside other words
    assert g.expand("DSI, RH.") == "DSI, RH. Direction SI Ressources Humaines"
    assert g.expand("DSI (Direction SI)") == "DSI (Direction SI)"  # already expanded
    assert [e.term for e in g.find("RH puis DSI")] == ["RH", "DSI"]


def test_yaml_list_and_csv(tmp_path):
    y = tmp_path / "g.yml"
    y.write_text(
        "- {term: SIRH, expansion: Système d'Information RH, synonyms: [logiciel RH, paie]}\n", encoding="utf-8"
    )
    assert Glossary.load(y).synonyms() == [["SIRH", "Système d'Information RH", "logiciel RH", "paie"]]
    c = tmp_path / "g.csv"
    c.write_text("term,expansion,synonyms\nCP,Congés Payés,congés|vacances\nPEE,Plan d'Épargne Entreprise\n", encoding="utf-8")
    g = Glossary.load(c)
    assert g.synonyms()[0] == ["CP", "Congés Payés", "congés", "vacances"]
    assert g.expand("PEE") == "PEE Plan d'Épargne Entreprise"
    nohead = tmp_path / "h.csv"
    nohead.write_text("DAF;Directeur Administratif et Financier\n", encoding="utf-8")
    assert Glossary.load(nohead).expand("DAF") == "DAF Directeur Administratif et Financier"


def test_errors_and_empty():
    with pytest.raises(ConfigError):
        Glossary.load("/nonexistent/g.yaml")
    assert Glossary().expand("DSI") == "DSI" and not Glossary()
