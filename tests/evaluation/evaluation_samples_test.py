"""The sample corpus must follow the filesystem connector's sidecar format."""

from __future__ import annotations

import asyncio
from pathlib import Path

import yaml

from ragkit.connectors.filesystem import FilesystemConnector
from ragkit.core.config import ConnectorConfig
from ragkit.core.models import DocumentStatus

SAMPLES = Path(__file__).resolve().parents[2] / "samples"
META_KEYS = {"title", "version", "status", "valid_from", "valid_to", "owner", "language", "acl", "metadata"}


def _documents():
    async def collect():
        connector = FilesystemConnector(
            ConnectorConfig(name="samples", type="filesystem", options={"path": str(SAMPLES)})
        )
        return {e.document.source_id: e.document async for e in connector.sync(None) if e.document}

    return asyncio.run(collect())


def test_sidecars_only_use_documented_keys():
    sidecars = list(SAMPLES.rglob("*.meta.yaml"))
    assert len(sidecars) >= 8
    for path in sidecars:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert set(data) <= META_KEYS, path
        assert data.get("status", "active") in {"active", "obsolete", "draft"}
        assert (path.with_name(path.name.removesuffix(".meta.yaml"))).is_file(), f"orphan {path}"


def test_corpus_through_filesystem_connector():
    docs = _documents()
    assert 10 <= len(docs) <= 14
    assert {d.mime_type for d in docs.values()} >= {"text/markdown", "text/html", "text/csv", "text/plain"}
    old = docs["procedures/archives/remboursement-frais-v2.md"]
    new = docs["procedures/remboursement-frais.md"]
    assert old.status == DocumentStatus.OBSOLETE and old.valid_to is not None
    assert new.status == DocumentStatus.ACTIVE and new.version == "3.0"
    hr = [d for sid, d in docs.items() if sid.startswith("rh-confidentiel/")]
    assert len(hr) >= 2 and all(d.acl == ["rh"] for d in hr)
    assert all(d.acl == [] for sid, d in docs.items() if not sid.startswith("rh-confidentiel/"))


def test_hidden_glossary_is_excluded_and_valid():
    assert ".glossary.yaml" not in _documents()
    glossary = yaml.safe_load((SAMPLES / ".glossary.yaml").read_text(encoding="utf-8"))
    assert glossary["NDF"] == "note de frais"
    assert glossary["PSSI"].startswith("politique de sécurité")
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in glossary.items())


def test_corpus_facts_used_by_dataset():
    read = lambda p: (SAMPLES / p).read_text(encoding="utf-8")  # noqa: E731
    assert "PRD-1042" in read("catalogue/catalogue-produits.csv")
    assert "25 € TTC par repas" in read("procedures/remboursement-frais.md")
    assert "20 € TTC par repas" in read("procedures/archives/remboursement-frais-v2.md")
    assert "<table>" in read("securite/politique-securite-si.html")
    # the acronym NDF is defined only in the hidden glossary, used rarely in the corpus
    assert read("procedures/remboursement-frais.md").count("NDF") == 1
