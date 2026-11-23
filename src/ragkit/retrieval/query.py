"""Query processing: normalization, glossary, rewrite, multi-query, HyDE, filter inference."""

from __future__ import annotations

import asyncio
import inspect
import re
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ragkit.core.interfaces import LLM
from ragkit.core.models import ChatMessage
from ragkit.core.observability import get_logger

if TYPE_CHECKING:
    from ragkit.app.container import Services

log = get_logger(__name__)

FilterInferer = Callable[[str], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]

_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_CITATION_RE = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")
_LEADING_LABEL_RE = re.compile(
    r"^\s*(question autonome|standalone question|question|requ[êe]te|query)\s*:\s*", re.I
)
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")

HISTORY_MESSAGES = 6
HISTORY_CHARS = 500

_PROMPTS = {
    "fr": {
        "rewrite_system": (
            "Tu reformules des questions. À partir de l'historique de la conversation et de la "
            "dernière question, écris UNE question autonome, compréhensible sans l'historique, "
            "dans la langue de la dernière question. Conserve tels quels les sigles, noms "
            "propres, références et codes. Ne réponds pas à la question. "
            "Réponds uniquement par la question reformulée."
        ),
        "rewrite_user": "Historique :\n{history}\n\nDernière question : {question}\n\nQuestion autonome :",
        "user": "Utilisateur",
        "assistant": "Assistant",
        "multi_system": (
            "Tu génères des reformulations de requêtes de recherche documentaire. "
            "Écris {n} reformulations différentes (synonymes, angle différent) de la question, "
            "une par ligne, sans numérotation ni commentaire."
        ),
        "hyde_system": (
            "Écris un court passage (3 phrases maximum) qui répondrait de façon plausible à la "
            "question, comme un extrait de documentation interne. Il ne sert qu'à la recherche : "
            "écris-le même si tu n'es pas certain."
        ),
    },
    "en": {
        "rewrite_system": (
            "You rewrite questions. From the conversation history and the last question, write "
            "ONE standalone question understandable without the history, in the language of the "
            "last question. Keep acronyms, proper nouns, references and codes unchanged. Do not "
            "answer the question. Reply with the rewritten question only."
        ),
        "rewrite_user": "History:\n{history}\n\nLast question: {question}\n\nStandalone question:",
        "user": "User",
        "assistant": "Assistant",
        "multi_system": (
            "You generate reformulations of document search queries. Write {n} different "
            "reformulations (synonyms, different angle) of the question, one per line, without "
            "numbering or commentary."
        ),
        "hyde_system": (
            "Write a short passage (3 sentences max) that would plausibly answer the question, "
            "like an excerpt of internal documentation. It is only used for search: write it "
            "even if you are not certain."
        ),
    },
}


def normalize_query(text: str) -> str:
    """Unicode NFKC, drop invisible/control characters, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_RE.sub("", text)
    text = _CONTROL_RE.sub(" ", text)
    return " ".join(text.split())


@dataclass
class PreparedQuery:
    original: str
    expanded: str  # normalized + glossary
    standalone: str  # after history-aware rewrite (== expanded when skipped)
    extra_queries: list[str] = field(default_factory=list)  # multi-query reformulations
    hyde_text: str | None = None
    inferred_filters: dict[str, Any] = field(default_factory=dict)


class QueryProcessor:
    """Turns a raw user question into the search inputs used by ``HybridRetriever``."""

    def __init__(
        self,
        services: Services,
        *,
        filter_inferer: FilterInferer | None = None,
        timeout: float = 15.0,
    ):
        self.services = services
        self.settings = services.settings
        self.filter_inferer = filter_inferer
        self.timeout = timeout
        self._glossary: Any = None
        self._glossary_loaded = False

    @property
    def _prompts(self) -> dict[str, str]:
        lang = self.settings.generation.language.lower()
        return _PROMPTS["en" if lang.startswith("en") else "fr"]

    # ------------------------------------------------------------------ glossary
    def _load_glossary(self) -> Any:
        if self._glossary_loaded:
            return self._glossary
        self._glossary_loaded = True
        path = self.settings.enrichment.glossary_path
        if not path:
            return None
        try:
            from ragkit.ingestion.glossary import Glossary
        except ImportError:
            log.info("Glossary module unavailable: query expansion disabled")
            return None
        try:
            self._glossary = Glossary.load(path)
        except Exception as exc:
            log.warning("Cannot load glossary %s: %s", path, exc)
        return self._glossary

    def expand_glossary(self, text: str) -> str:
        glossary = self._load_glossary()
        if glossary is None:
            return text
        try:
            return str(glossary.expand(text))
        except Exception as exc:
            log.warning("Glossary expansion failed: %s", exc)
            return text

    # ------------------------------------------------------------------ LLM helpers
    async def _complete(self, system: str, user: str, max_tokens: int) -> str | None:
        llm: LLM = self.services.rewrite_llm
        try:
            result = await asyncio.wait_for(
                llm.complete(
                    [
                        ChatMessage(role="system", content=system),
                        ChatMessage(role="user", content=user),
                    ],
                    temperature=0.0,
                    max_tokens=max_tokens,
                ),
                self.timeout,
            )
        except Exception as exc:  # fall back to the raw question: never fail the request
            log.warning("Query LLM call failed (%s): %s", type(exc).__name__, exc)
            return None
        return result.text.strip() or None

    def _format_history(self, history: Sequence[ChatMessage]) -> str:
        p = self._prompts
        lines = []
        for m in [m for m in history if m.role != "system"][-HISTORY_MESSAGES:]:
            content = _CITATION_RE.sub("", m.content).strip()
            if len(content) > HISTORY_CHARS:
                content = content[:HISTORY_CHARS] + "…"
            lines.append(f"{p['user'] if m.role == 'user' else p['assistant']} : {content}")
        return "\n".join(lines)

    @staticmethod
    def _first_line(text: str) -> str:
        for line in text.splitlines():
            line = _LEADING_LABEL_RE.sub("", line).strip().strip("\"«»“”'").strip()
            if line:
                return line
        return ""

    # ------------------------------------------------------------------ steps
    async def rewrite(self, question: str, history: Sequence[ChatMessage]) -> str:
        """Standalone question from the history; the raw question on any failure."""
        if not (self.settings.retrieval.query_rewrite and any(m.role != "system" for m in history)):
            return question
        p = self._prompts
        raw = await self._complete(
            p["rewrite_system"],
            p["rewrite_user"].format(history=self._format_history(history), question=question),
            max_tokens=200,
        )
        rewritten = self._first_line(raw) if raw else ""
        if not rewritten or len(rewritten) > max(400, 4 * len(question)):
            return question
        return rewritten

    async def multi_query(self, question: str, n: int) -> list[str]:
        if n <= 0:
            return []
        raw = await self._complete(
            self._prompts["multi_system"].format(n=n), question, max_tokens=60 * n + 40
        )
        if not raw:
            return []
        seen = {question.casefold()}
        out: list[str] = []
        for line in raw.splitlines():
            line = _LIST_PREFIX_RE.sub("", line).strip().strip('"«»“”')
            key = line.casefold()
            if line and key not in seen:
                seen.add(key)
                out.append(line)
        return out[:n]

    async def hyde(self, question: str) -> str | None:
        return await self._complete(self._prompts["hyde_system"], question, max_tokens=200)

    async def infer_filters(self, question: str) -> dict[str, Any]:
        if self.filter_inferer is None:
            return {}
        try:
            result = self.filter_inferer(question)
            if inspect.isawaitable(result):
                result = await result
            return dict(result)
        except Exception as exc:
            log.warning("Filter inference failed: %s", exc)
            return {}

    async def prepare(self, question: str, history: Sequence[ChatMessage] = ()) -> PreparedQuery:
        cfg = self.settings.retrieval
        normalized = normalize_query(question)
        expanded = self.expand_glossary(normalized)
        standalone = await self.rewrite(expanded, history)
        extra, hyde, filters = await asyncio.gather(
            self.multi_query(standalone, cfg.multi_query),
            self.hyde(standalone) if cfg.hyde else _none(),
            self.infer_filters(standalone),
        )
        return PreparedQuery(
            original=question,
            expanded=expanded,
            standalone=standalone,
            extra_queries=extra,
            hyde_text=hyde,
            inferred_filters=filters,
        )


async def _none() -> None:
    return None
