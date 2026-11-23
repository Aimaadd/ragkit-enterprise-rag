"""Business glossary: acronym expansion for ingestion (embedding text) and queries.

Stable public API (also used by retrieval for query expansion)::

    g = Glossary.load("config/glossary.yaml")      # or .csv
    g.expand("Quel est le délai de la DSI ?")
    # -> "Quel est le délai de la DSI ? Direction des Systèmes d'Information"
    g.synonyms()   # [["DSI", "Direction des Systèmes d'Information", "service informatique"], ...]

YAML formats accepted::

    DSI: Direction des Systèmes d'Information          # mapping SIGLE: expansion
    RTT: {expansion: Réduction du Temps de Travail, synonyms: [jours de repos]}

    - {term: DSI, expansion: Direction des Systèmes d'Information, synonyms: [service informatique]}

CSV: header ``term,expansion,synonyms`` (synonyms separated by ``|`` or ``;``); without a header
the first two columns are used.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ragkit.core.errors import ConfigError


@dataclass(frozen=True)
class GlossaryEntry:
    term: str
    expansion: str
    synonyms: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_acronym(self) -> bool:
        """Acronyms (no lowercase letters, one word) match case-sensitively."""
        t = self.term
        return " " not in t and t == t.upper() and any(c.isalpha() for c in t)


def _split_synonyms(value: Any) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return tuple(s.strip() for s in re.split(r"[|;]", value) if s.strip())
    return tuple(str(s).strip() for s in value if str(s).strip())


class Glossary:
    """Acronym -> expansion (+ synonyms) lookup with word-boundary matching."""

    def __init__(self, entries: Iterable[GlossaryEntry] = ()) -> None:
        self.entries: list[GlossaryEntry] = list(entries)
        self._regex: re.Pattern[str] | None = None
        self._by_term: dict[str, GlossaryEntry] = {}
        self._rebuild()

    # ------------------------------------------------------------------ construction

    @classmethod
    def load(cls, path: str | Path) -> Glossary:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"Glossary file not found: {p}")
        text = p.read_text(encoding="utf-8-sig")
        if p.suffix.lower() in (".csv", ".tsv"):
            return cls._from_csv(text, "\t" if p.suffix.lower() == ".tsv" else None)
        return cls.from_data(yaml.safe_load(text) or {})

    @classmethod
    def from_data(cls, data: Any) -> Glossary:
        entries: list[GlossaryEntry] = []
        if isinstance(data, Mapping) and isinstance(data.get("glossary"), Mapping | list):
            data = data["glossary"]
        if isinstance(data, Mapping):
            for term, value in data.items():
                if isinstance(value, Mapping):
                    entries.append(
                        GlossaryEntry(
                            str(term), str(value.get("expansion", "")), _split_synonyms(value.get("synonyms"))
                        )
                    )
                else:
                    entries.append(GlossaryEntry(str(term), str(value)))
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, Mapping) or "term" not in item:
                    raise ConfigError(f"Invalid glossary entry: {item!r}")
                entries.append(
                    GlossaryEntry(
                        str(item["term"]),
                        str(item.get("expansion", "")),
                        _split_synonyms(item.get("synonyms")),
                    )
                )
        else:
            raise ConfigError("Glossary must be a mapping or a list")
        return cls(e for e in entries if e.term.strip())

    @classmethod
    def _from_csv(cls, text: str, delimiter: str | None) -> Glossary:
        if delimiter is None:
            try:
                delimiter = csv.Sniffer().sniff(text[:2048], delimiters=",;\t").delimiter
            except csv.Error:
                delimiter = ","
        rows = [r for r in csv.reader(text.splitlines(), delimiter=delimiter) if r and any(r)]
        if rows and rows[0] and rows[0][0].strip().lower() in ("term", "terme", "sigle", "acronym"):
            rows = rows[1:]
        entries = [
            GlossaryEntry(
                r[0].strip(),
                r[1].strip() if len(r) > 1 else "",
                _split_synonyms(r[2]) if len(r) > 2 else (),
            )
            for r in rows
            if r[0].strip()
        ]
        return cls(entries)

    def _rebuild(self) -> None:
        self._by_term = {}
        for e in self.entries:
            self._by_term[e.term if e.is_acronym else e.term.casefold()] = e
        terms = sorted({e.term for e in self.entries}, key=len, reverse=True)
        self._regex = (
            re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")(?!\w)", re.I)
            if terms
            else None
        )

    # ------------------------------------------------------------------ API

    def __len__(self) -> int:
        return len(self.entries)

    def __bool__(self) -> bool:
        return bool(self.entries)

    def find(self, text: str) -> list[GlossaryEntry]:
        """Entries whose term occurs in ``text`` (acronyms case-sensitive), in order of appearance."""
        if self._regex is None:
            return []
        found: dict[str, GlossaryEntry] = {}
        for m in self._regex.finditer(text):
            token = m.group(0)
            entry = self._by_term.get(token) or self._by_term.get(token.casefold())
            if entry is None or (entry.is_acronym and token != entry.term):
                continue
            found.setdefault(entry.term, entry)
        return list(found.values())

    def expand(self, text: str) -> str:
        """Append the expansion of every glossary term found in ``text``.

        Expansions already present in the text are skipped; the original text is untouched.
        """
        lowered = text.casefold()
        extra = [
            e.expansion
            for e in self.find(text)
            if e.expansion and e.expansion.casefold() not in lowered
        ]
        return f"{text} {' '.join(extra)}" if extra else text

    def synonyms(self) -> list[list[str]]:
        """Synonym groups for lexical indexes: ``[term, expansion, *synonyms]`` per entry."""
        return [
            [t for t in (e.term, e.expansion, *e.synonyms) if t] for e in self.entries
        ]

    def to_solr_synonyms(self) -> list[str]:
        """Same groups in Solr/OpenSearch ``synonym`` filter format (lower-cased, comma separated)."""
        return [", ".join(dict.fromkeys(t.lower() for t in g)) for g in self.synonyms() if len(g) > 1]
