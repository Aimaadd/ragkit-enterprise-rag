"""Helpers shared by the index implementations: filter semantics, slugs, payloads.

Filter semantics (identical for every backend, enforced by the contract tests):

* ``principals`` / ``statuses``: required; empty list => no results. A chunk matches
  principals if its ACL intersects them (an empty ACL matches nobody).
* ``source_systems`` / ``document_ids`` / ``languages`` / ``kinds``: ``None`` or ``[]`` => no
  restriction, otherwise membership.
* ``valid_at``: ``valid_from <= valid_at <= valid_to`` with null bounds unbounded.
* ``metadata``: for every key, the document metadata OR the chunk metadata must contain the
  value (PostgreSQL ``@>`` semantics: equality, a list value must be a subset, a scalar also
  matches an element of a stored list, nested dicts match by containment). Qdrant/OpenSearch
  flatten document+chunk metadata together, so a multi-term filter on ONE key (list/dict value)
  may be satisfied by the union of both sides (slightly more permissive, never for ACL).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from datetime import date
from typing import Any
from uuid import UUID

import numpy as np

from ragkit.core.models import IndexedChunk, ScoredChunk, SearchFilters

MIN_ORD = 0  # sentinel for "no lower bound" in integer date fields
MAX_ORD = 9_999_999  # sentinel for "no upper bound"


def slug(value: str, max_len: int = 40) -> str:
    """Lowercase identifier-safe slug; long names are truncated with a short hash."""
    s = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "model"
    if len(s) > max_len:
        s = f"{s[: max_len - 9].rstrip('_')}_{hashlib.sha1(value.encode()).hexdigest()[:8]}"
    return s


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return list(vector) if norm == 0 else [x / norm for x in vector]


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def date_ord(d: date | None, default: int) -> int:
    return d.toordinal() if d is not None else default


# --------------------------------------------------------------------------- metadata match


def _contains(stored: Any, wanted: Any) -> bool:
    """Mimic jsonb ``stored @> wanted`` (scalars compare by type-aware equality)."""
    if isinstance(wanted, dict):
        return isinstance(stored, dict) and all(
            k in stored and _contains(stored[k], v) for k, v in wanted.items()
        )
    if isinstance(wanted, list):
        return isinstance(stored, list) and all(
            any(_contains(s, w) for s in stored) for w in wanted
        )
    if isinstance(stored, (dict, list)) or isinstance(wanted, bool) != isinstance(stored, bool):
        return False
    return stored == wanted


def metadata_matches(stored: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """True if every wanted key is contained in ``stored`` (value or one list element)."""
    for key, value in wanted.items():
        if key not in stored:
            return False
        if not (_contains(stored[key], value) or _contains(stored[key], [value])):
            return False
    return True


def chunk_matches(chunk: IndexedChunk, f: SearchFilters) -> bool:
    """Reference implementation of SearchFilters on an IndexedChunk (memory backends)."""
    if not f.principals or not f.statuses:
        return False
    if chunk.status not in f.statuses or not set(chunk.acl).intersection(f.principals):
        return False
    if f.source_systems and chunk.source_system not in f.source_systems:
        return False
    if f.document_ids and chunk.document_id not in f.document_ids:
        return False
    if f.languages and chunk.language not in f.languages:
        return False
    if f.kinds and chunk.kind not in f.kinds:
        return False
    if f.valid_at is not None:
        if chunk.valid_from is not None and chunk.valid_from > f.valid_at:
            return False
        if chunk.valid_to is not None and chunk.valid_to < f.valid_at:
            return False
    # each key may be satisfied by the document metadata or by the chunk metadata
    return all(
        metadata_matches(chunk.doc_metadata, {k: v}) or metadata_matches(chunk.metadata, {k: v})
        for k, v in f.metadata.items()
    )


def to_scored(chunk: IndexedChunk, score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        score=float(score),
        content=chunk.content,
        section_path=chunk.section_path,
        page=chunk.page,
        kind=chunk.kind,
        parent_id=chunk.parent_id,
        title=chunk.title,
        url=chunk.url,
        version=chunk.version,
        source_system=chunk.source_system,
        metadata=chunk.metadata,
    )


# --------------------------------------------------------------------------- flattened metadata


def encode_scalar(value: Any) -> str:
    """Typed string form of a JSON scalar (so 1, "1" and true stay distinct)."""
    if isinstance(value, bool):
        return f"b:{str(value).lower()}"
    if isinstance(value, (int, float)):
        f = float(value)
        return f"n:{int(f)}" if f.is_integer() else f"n:{f!r}"
    return f"s:{value}"


def _walk(prefix: str, value: Any) -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _walk(f"{prefix}.{k}" if prefix else str(k), v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _walk(prefix, v)
    elif value is not None and prefix:
        yield prefix, value


def flatten_metadata(*sources: dict[str, Any]) -> list[str]:
    """``["key=<typed value>", ...]`` for doc and chunk metadata (keyword array field)."""
    out: dict[str, None] = {}
    for src in sources:
        for path, value in _walk("", src or {}):
            out[f"{path}={encode_scalar(value)}"] = None
    return list(out)


def metadata_terms(wanted: dict[str, Any]) -> list[str]:
    """Terms that must ALL be present in the flattened field for a metadata filter."""
    return list(dict.fromkeys(f"{p}={encode_scalar(v)}" for p, v in _walk("", wanted)))


# --------------------------------------------------------------------------- payload (qdrant/opensearch)


def chunk_payload(c: IndexedChunk) -> dict[str, Any]:
    """Denormalized document stored with each chunk in the document-oriented backends."""
    return {
        "chunk_id": str(c.id),
        "document_id": str(c.document_id),
        "chunk_index": c.chunk_index,
        "content": c.content,
        "section_path": c.section_path,
        "page": c.page,
        "kind": c.kind,
        "parent_id": str(c.parent_id) if c.parent_id else None,
        "title": c.title,
        "url": c.url,
        "version": c.version,
        "source_system": c.source_system,
        "language": c.language,
        "status": c.status.value,
        "acl": list(c.acl),
        "valid_from": date_ord(c.valid_from, MIN_ORD),
        "valid_to": date_ord(c.valid_to, MAX_ORD),
        "meta_kv": flatten_metadata(c.doc_metadata, c.metadata),
        "chunk_metadata": c.metadata,
    }


def scored_from_payload(p: dict[str, Any], score: float) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=UUID(p["chunk_id"]),
        document_id=UUID(p["document_id"]),
        score=float(score),
        content=p.get("content") or "",
        section_path=p.get("section_path"),
        page=p.get("page"),
        kind=p.get("kind") or "chunk",
        parent_id=UUID(p["parent_id"]) if p.get("parent_id") else None,
        title=p.get("title"),
        url=p.get("url"),
        version=p.get("version"),
        source_system=p.get("source_system"),
        metadata=p.get("chunk_metadata") or {},
    )
