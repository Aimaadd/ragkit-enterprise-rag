"""Small text helpers shared by guardrails and the offline LLM (no external dependency)."""

from __future__ import annotations

import re
import unicodedata

_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    le la les un une des du de d l et ou mais donc or ni car que qui quoi dont ou
    ce cet cette ces se sa son ses leur leurs mon ma mes ton ta tes notre nos votre vos
    je tu il elle on nous vous ils elles me te lui y en au aux par pour sur sous dans avec sans
    est sont etre ete suis es sommes etes fait faire peut peux peuvent dois doit doivent
    quel quelle quels quelles comment combien quand pourquoi est-ce
    pas plus moins tres tout tous toute toutes si ne n qu
    the a an and or but of to in on at for with without by from is are was were be been
    what which who whom whose how when why where does do did can could should would
    this that these those it its my your our their i you he she we they me him her us them
    """.split()
)


def fold(text: str) -> str:
    """Lowercase, strip accents, unify apostrophes."""
    text = unicodedata.normalize("NFKD", text.translate(_APOSTROPHES))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(fold(text))


def stem(token: str, prefix: int = 6) -> str:
    """Crude language-agnostic stem: drop plural marks, keep a prefix (matches FR morphology)."""
    if len(token) > 4 and token[-1] in "sx":
        token = token[:-1]
    return token[:prefix]


def significant_stems(text: str, prefix: int = 6) -> set[str]:
    return {stem(t, prefix) for t in tokens(text) if len(t) >= 3 and t not in STOPWORDS}


def join_natural(items: list[str], conj: str) -> str:
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {conj} {items[-1]}"
