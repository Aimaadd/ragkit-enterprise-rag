"""French-first text analysis shared by the lexical backends and the hash embedder.

Pipeline: NFKC + lowercase + accent folding -> elision removal (``l'``, ``qu'``...) ->
tokenization that keeps codes intact (``ISO-27001`` yields ``iso-27001`` *and* ``iso``,
``27001``) -> stopword removal (FR + EN) -> conservative light French stemming.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

# --------------------------------------------------------------------------- folding


_LIGATURES = str.maketrans({"œ": "oe", "æ": "ae", "’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'"})


def fold(text: str) -> str:
    """Lowercase and strip accents (``Électricité`` -> ``electricite``)."""
    text = unicodedata.normalize("NFKC", text).lower().translate(_LIGATURES)
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


# --------------------------------------------------------------------------- stopwords

_FR_STOPWORDS = """
a au aux avec ce ces cet cette ceci cela ca celle celles celui ceux chaque comme comment dans de des
du donc dont elle elles en entre est et etaient etais etait etant ete etes etre eu eux il ils je
la le les leur leurs lors lui ma mais me meme mes moi mon ne ni nos notre nous on ou par pas pour
qu que quel quelle quelles quels qui sa sans se ses si son sont sur ta te tes toi ton tous tout
toute toutes tres tu un une vos votre vous y ai as avons avez ont avait avaient aura auront sera
seront soit sont suis sommes serait etre avoir fait faire peut peuvent plus moins aussi alors ainsi
car cependant lorsque puis quand afin ici voici voila deja encore tel telle tels telles
"""

_EN_STOPWORDS = """
a an and are as at be been being but by can could did do does for from had has have how i if in into
is it its of on or our s so such than that the their them then there these they this those to was
we were what when where which who whom why will with would you your
"""

STOPWORDS_FR: frozenset[str] = frozenset(fold(w) for w in _FR_STOPWORDS.split())
STOPWORDS_EN: frozenset[str] = frozenset(fold(w) for w in _EN_STOPWORDS.split())
ELISION_ARTICLES = (
    "l",
    "d",
    "j",
    "m",
    "t",
    "s",
    "n",
    "c",
    "qu",
    "jusqu",
    "lorsqu",
    "puisqu",
    "quoiqu",
)

_ELISION_RE = re.compile(r"\b(?:" + "|".join(ELISION_ARTICLES) + r")'", re.IGNORECASE)
# a token: alphanumerics, optionally joined by - . _ / (intra-word separators)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-._/][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-._/]")


# --------------------------------------------------------------------------- stemming


def stem_fr(word: str) -> str:
    """Light French stemmer on accent-folded words: plural, feminine and a few suffixes.

    Deliberately conservative: only plain alphabetic words of 4+ letters are touched, and
    the stem is only meant to be *consistent* between documents and queries.
    """
    if len(word) < 4 or not word.isalpha():
        return word
    w = word
    if w.endswith("eaux"):
        w = w[:-1]
    elif w.endswith("aux") and len(w) > 5:
        w = w[:-3] + "al"
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5:
        if w.endswith("ives"):
            w = w[:-3] + "f"
        elif w.endswith("ive"):
            w = w[:-3] + "if"
        elif w.endswith("elle"):
            w = w[:-4] + "el"
        elif w.endswith("ienne"):
            w = w[:-5] + "ien"
    if len(w) > 4 and w.endswith("e") and not w.endswith(("ee", "ie")):
        w = w[:-1]
    elif len(w) > 4 and w.endswith("ee"):
        w = w[:-2]
    return w


def stem_en(word: str) -> str:
    """Plural-only English stemming (``policies`` -> ``policy``, ``rules`` -> ``rule``)."""
    if len(word) < 4 or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


# --------------------------------------------------------------------------- synonyms


def _words(text: str) -> list[str]:
    return _TOKEN_RE.findall(_ELISION_RE.sub("", fold(text)).replace("aujourd'hui", "aujourdhui"))


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in re.split(r"[;|]", value) if p.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


class SynonymMap:
    """Equivalence groups of terms/phrases (``rh`` == ``ressources humaines``).

    Accepts a mapping ``term -> [synonyms]`` (a string value counts as one synonym, so a
    glossary ``RH: Ressources Humaines`` works too), a list of groups, or a YAML file with
    one of those (optionally under a ``synonyms`` key).
    """

    def __init__(self, groups: Iterable[Iterable[str]] = ()):
        self.groups: list[list[str]] = []
        self._by_key: dict[tuple[str, ...], list[int]] = {}
        self._max_len = 1
        for group in groups:
            self._add(list(group))

    @classmethod
    def load(cls, source: Any) -> SynonymMap:
        """Build from ``None``, a SynonymMap, a path, a dict or a list of groups."""
        if source is None or source == {} or source == []:
            return cls()
        if isinstance(source, SynonymMap):
            return source
        if isinstance(source, (str, Path)):
            data = yaml.safe_load(Path(source).expanduser().read_text(encoding="utf-8")) or {}
            if isinstance(data, dict) and "synonyms" in data:
                data = data["synonyms"]
            return cls.load(data)
        if isinstance(source, Mapping):
            return cls([[k, *_as_list(v)] for k, v in source.items()])
        return cls([_as_list(g) if not isinstance(g, (list, tuple)) else list(g) for g in source])

    def _add(self, terms: list[str]) -> None:
        terms = [t.strip() for t in terms if t and t.strip()]
        keys = [tuple(_words(t)) for t in terms]
        if len(terms) < 2 or not all(keys):
            return
        idx = len(self.groups)
        self.groups.append(terms)
        for key in keys:
            self._by_key.setdefault(key, []).append(idx)
            self._max_len = max(self._max_len, len(key))

    def __bool__(self) -> bool:
        return bool(self.groups)

    def match(self, words: list[str]) -> list[tuple[int, int, list[str]]]:
        """Find synonym groups in a list of folded words: ``(start, end, alternatives)``."""
        found: list[tuple[int, int, list[str]]] = []
        i = 0
        while i < len(words):
            hit = False
            for n in range(min(self._max_len, len(words) - i), 0, -1):
                key = tuple(words[i : i + n])
                if key in self._by_key:
                    alts: list[str] = []
                    for gi in self._by_key[key]:
                        for term in self.groups[gi]:
                            if tuple(_words(term)) != key and term not in alts:
                                alts.append(term)
                    found.append((i, i + n, alts))
                    i += n
                    hit = True
                    break
            if not hit:
                i += 1
        return found

    def expand_terms(self, query: str) -> list[str]:
        """Extra raw terms/phrases for a query (to be analyzed by the caller)."""
        out: list[str] = []
        for _, _, alts in self.match(_words(query)):
            out.extend(a for a in alts if a not in out)
        return out

    def variants(self, query: str, limit: int = 8) -> list[str]:
        """Query rewrites, one per synonym (used by engines that cannot expand natively)."""
        raw = query.split()
        folded = [_words(w) for w in raw]
        flat: list[tuple[int, str]] = [(i, t) for i, ts in enumerate(folded) for t in ts]
        result: list[str] = []
        for start, end, alts in self.match([t for _, t in flat]):
            lo, hi = flat[start][0], flat[end - 1][0]
            for alt in alts:
                phrase = f'"{alt}"' if len(alt.split()) > 1 else alt
                variant = " ".join([*raw[:lo], phrase, *raw[hi + 1 :]])
                if variant not in result:
                    result.append(variant)
                if len(result) >= limit:
                    return result
        return result

    def solr_rules(self) -> list[str]:
        """Rules for an Elasticsearch/OpenSearch ``synonym_graph`` filter (folded)."""
        rules = []
        for group in self.groups:
            terms = list(dict.fromkeys(" ".join(_words(t)) for t in group))
            if len(terms) > 1:
                rules.append(", ".join(terms))
        return rules


# --------------------------------------------------------------------------- analyzer


class Analyzer:
    """Turns text into index terms.

    ``language``: ``fr`` (FR+EN stopwords, light French stemming), ``en`` (EN stopwords,
    plural stemming) or ``none`` (no stopwords, no stemming; keeps everything).
    """

    def __init__(
        self,
        language: str = "fr",
        synonyms: Any = None,
        stopwords: Iterable[str] | None = None,
    ):
        lang = (language or "none").lower()[:2]
        self.language = lang if lang in {"fr", "en"} else "none"
        self.synonyms = SynonymMap.load(synonyms)
        if stopwords is not None:
            self.stopwords = frozenset(fold(w) for w in stopwords)
        elif self.language == "fr":
            self.stopwords = STOPWORDS_FR | STOPWORDS_EN
        elif self.language == "en":
            self.stopwords = STOPWORDS_EN
        else:
            self.stopwords = frozenset()
        self._stem = {"fr": stem_fr, "en": stem_en}.get(self.language, lambda w: w)

    def tokens(self, text: str) -> list[str]:
        """Analyzed terms in order. Code-like tokens are followed by their split parts."""
        out: list[str] = []
        for raw in _words(text):
            if _SPLIT_RE.search(raw):
                parts = [p for p in _SPLIT_RE.split(raw) if p]
                out.append(raw)
                for p in parts:
                    if p not in self.stopwords:
                        out.append(self._stem(p))
            elif raw not in self.stopwords:
                out.append(self._stem(raw))
        return out

    def query_terms(self, query: str, expand: bool = True) -> list[str]:
        """Unique query terms, with synonym expansion when configured."""
        terms = self.tokens(query)
        if expand and self.synonyms:
            for extra in self.synonyms.expand_terms(query):
                terms.extend(self.tokens(extra))
        return list(dict.fromkeys(terms))


_CODE_RE = re.compile(r"\b[\w]*\d[\w]*(?:[-._/][\w]+)*\b|\b[A-Za-z]{2,}[-_/][\w-]+\b")


def code_like_tokens(query: str) -> list[str]:
    """Raw tokens that look like codes/references (``PRC-042``, ``v3.2``, ``ISO27001``)."""
    seen: dict[str, None] = {}
    for m in _CODE_RE.finditer(query):
        tok = m.group(0).strip("-._/")
        if len(tok) >= 3 and any(c.isdigit() for c in tok):
            seen[tok] = None
    return list(seen)
