"""The shipped example configuration and glossary must stay loadable by the real components."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ragkit.core import registry
from ragkit.core.config import load_settings
from ragkit.core.errors import MissingDependencyError

ROOT = Path(__file__).resolve().parents[2]
PROD = ROOT / "config" / "ragkit.production.example.yaml"


def _dummy_env() -> dict[str, str]:
    names = re.findall(r"\$\{([A-Z_]+)", PROD.read_text(encoding="utf-8"))
    env = {name: f"dummy-{name.lower()}" for name in names}
    env["GOOGLE_SERVICE_ACCOUNT_JSON"] = (
        '{"type": "service_account", "client_email": "a@b.iam.gserviceaccount.com",'
        ' "private_key": "k", "token_uri": "https://oauth2.googleapis.com/token"}'
    )
    return env


def test_production_example_is_valid_settings():
    settings = load_settings(PROD, env={})
    assert settings.profile == "production"
    assert settings.auth.mode == "oidc" and settings.auth.group_mapping
    assert settings.llm.type == "fallback"
    assert [p["type"] for p in settings.llm.options["providers"]][:2] == ["anthropic", "openai_compatible"]
    assert settings.rewrite_llm is not None
    assert settings.retrieval.min_rerank_score == 0.25
    assert {g.type for g in settings.guardrails} == {"prompt_injection", "pii_regex", "scope"}
    assert settings.observability.tracer.type == "langfuse"
    assert settings.evaluation.thresholds["acl_leak_rate"] == 0
    assert {c.type for c in settings.connectors} >= {
        "sharepoint", "confluence", "google_drive", "jira", "servicenow", "web", "s3",
    }
    assert all(c.schedule for c in settings.connectors)


def test_production_example_has_no_inline_secrets():
    text = PROD.read_text(encoding="utf-8")
    assert not re.search(r"(?i)(secret|password|token|api_key)\s*:\s*[\"']?(?!\$\{)[A-Za-z0-9]{12,}", text)


@pytest.mark.parametrize(
    "kind,field",
    [
        ("metadata_store", "metadata_store"), ("object_store", "object_store"), ("queue", "queue"),
        ("parser", "parser"), ("chunker", "chunker"), ("embedder", "embedder"),
        ("vector_index", "vector_index"), ("lexical_index", "lexical_index"),
        ("reranker", "reranker"), ("llm", "llm"), ("llm", "rewrite_llm"),
    ],
)
def test_production_components_resolve_and_accept_their_options(kind, field):
    settings = load_settings(PROD, env=_dummy_env())
    try:
        registry.create(kind, getattr(settings, field))
    except MissingDependencyError:
        pytest.skip("optional dependency not installed")


def test_production_guardrails_and_connectors_instantiate():
    settings = load_settings(PROD, env=_dummy_env())
    for guardrail in settings.guardrails:
        registry.create("guardrail", guardrail)
    for connector in settings.connectors:
        try:
            registry.create_connector(connector)
        except MissingDependencyError:
            continue


def test_sample_glossary_loads_with_the_real_glossary_class():
    from ragkit.ingestion.glossary import Glossary

    glossary = Glossary.load(ROOT / "samples" / ".glossary.yaml")
    expanded = glossary.expand("Comment soumettre une NDF ?")
    assert "note de frais" in expanded
    assert "politique de sécurité" in glossary.expand("Que dit la PSSI ?")
