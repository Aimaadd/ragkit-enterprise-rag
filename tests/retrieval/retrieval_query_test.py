import sys
import types

from ragkit.core.config import EnrichmentConfig, RetrievalConfig, Settings
from ragkit.core.models import ChatMessage
from ragkit.retrieval.query import QueryProcessor, normalize_query
from ragkit.retrieval.testing import FakeLLM, make_services


def test_normalize_query():
    assert normalize_query("  Bonjour \u200b  le\tmonde \n ") == "Bonjour le monde"
    assert normalize_query("ﬁn\u00a0du\u00a0mois") == "fin du mois"  # NFKC: ligature + nbsp
    assert normalize_query("a\x00b") == "a b"


async def test_glossary_absent_is_tolerated(monkeypatch):
    monkeypatch.setitem(sys.modules, "ragkit.ingestion.glossary", None)  # forces ImportError
    services = make_services(Settings(enrichment=EnrichmentConfig(glossary_path="g.yaml")))
    prepared = await QueryProcessor(services).prepare("  Combien de CP ?", [])
    assert prepared.standalone == "Combien de CP ?"


async def test_glossary_expansion_when_available(monkeypatch):
    class Glossary:
        @classmethod
        def load(cls, path):
            return cls()

        def expand(self, text):
            return text.replace("CP", "CP (congés payés)")

    module = types.ModuleType("ragkit.ingestion.glossary")
    module.Glossary = Glossary
    monkeypatch.setitem(sys.modules, "ragkit.ingestion.glossary", module)
    services = make_services(Settings(enrichment=EnrichmentConfig(glossary_path="g.yaml")))
    prepared = await QueryProcessor(services).prepare("Combien de CP ?", [])
    assert prepared.standalone == "Combien de CP (congés payés) ?"


async def test_rewrite_prompt_is_short_french_with_zero_temperature():
    seen = {}

    class Spy(FakeLLM):
        async def complete(
            self, messages, *, temperature=None, max_tokens=None, model=None, json_mode=False
        ):
            seen.update(temperature=temperature, max_tokens=max_tokens)
            return await super().complete(messages)

    llm = Spy(['Question autonome : "Quel est le délai pour les CDD ?"'])
    services = make_services(
        Settings(retrieval=RetrievalConfig(query_rewrite=True)), rewrite_llm=llm
    )
    history = [
        ChatMessage(role="user", content="délai de préavis ?"),
        ChatMessage(role="assistant", content="1 mois"),
    ]
    out = await QueryProcessor(services).rewrite("et pour les CDD ?", history)
    assert out == "Quel est le délai pour les CDD ?"  # label and quotes stripped
    assert seen["temperature"] == 0.0
    assert "Historique" in llm.calls[0][1].content


async def test_rewrite_rejects_runaway_output():
    llm = FakeLLM(["x" * 5000])
    services = make_services(
        Settings(retrieval=RetrievalConfig(query_rewrite=True)), rewrite_llm=llm
    )
    history = [ChatMessage(role="user", content="a")]
    assert await QueryProcessor(services).rewrite("question ?", history) == "question ?"


async def test_filter_inference_hook_sync_and_async():
    services = make_services(Settings())
    sync = QueryProcessor(services, filter_inferer=lambda q: {"year": 2024})

    async def inferer(q):
        return {"dept": "rh"}

    assert (await sync.prepare("q", [])).inferred_filters == {"year": 2024}
    assert (
        await QueryProcessor(services, filter_inferer=inferer).prepare("q", [])
    ).inferred_filters == {"dept": "rh"}

    def broken(q):
        raise ValueError

    assert (
        await QueryProcessor(services, filter_inferer=broken).prepare("q", [])
    ).inferred_filters == {}
    assert (await QueryProcessor(services).prepare("q", [])).inferred_filters == {}
