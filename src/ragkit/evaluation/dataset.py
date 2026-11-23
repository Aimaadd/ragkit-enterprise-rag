"""Evaluation dataset: JSONL, one question per line, validated with pydantic.

Schema (see ``docs/evaluation.md``)::

    {"id": "q001", "question": "...", "expected_answer": "...",
     "expected_sources": [{"source_id": "procedures/x.md", "section": "2.1 Repas"}],
     "category": "procedure", "difficulty": "easy|medium|hard", "answerable": true,
     "user_groups": ["public"], "must_not_cite": ["rh-confidentiel/x.md"]}

``expected_sources`` entries may also be plain strings (the source id).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ragkit.core.errors import RagkitError


class DatasetError(RagkitError):
    """Invalid or unreadable evaluation dataset."""


class ExpectedSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str  # DocumentRecord.source_id (path relative to the connector root)
    section: str | None = None


class EvalItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    expected_answer: str = ""
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    category: str = "general"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    answerable: bool = True
    user_groups: list[str] = Field(default_factory=lambda: ["public"])
    must_not_cite: list[str] = Field(default_factory=list)

    @field_validator("expected_sources", mode="before")
    @classmethod
    def _coerce_sources(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [{"source_id": v} if isinstance(v, str) else v for v in value]
        return value

    @model_validator(mode="after")
    def _check(self) -> EvalItem:
        if self.answerable and not self.expected_sources:
            raise ValueError("answerable items need at least one expected source")
        if not self.answerable and self.expected_sources:
            raise ValueError("unanswerable items must not list expected sources")
        overlap = {s.source_id for s in self.expected_sources} & set(self.must_not_cite)
        if overlap:
            raise ValueError(f"sources both expected and forbidden: {sorted(overlap)}")
        return self

    @property
    def expected_source_ids(self) -> list[str]:
        return list(dict.fromkeys(s.source_id for s in self.expected_sources))


def parse_dataset(text: str, origin: str = "<string>") -> list[EvalItem]:
    """Parse JSONL text. Blank lines and ``#`` comment lines are ignored."""
    items: list[EvalItem] = []
    errors: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            items.append(EvalItem.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            errors.append(f"{origin}:{lineno}: {exc}")
    duplicates = [i for i, n in Counter(it.id for it in items).items() if n > 1]
    if duplicates:
        errors.append(f"{origin}: duplicate ids {duplicates}")
    if errors:
        raise DatasetError("Invalid evaluation dataset:\n" + "\n".join(errors))
    if not items:
        raise DatasetError(f"{origin}: dataset is empty")
    return items


def load_dataset(path: str | Path) -> list[EvalItem]:
    p = Path(path)
    if not p.is_file():
        raise DatasetError(f"Dataset not found: {p}")
    return parse_dataset(p.read_text(encoding="utf-8"), origin=str(p))


def check_sources_exist(items: list[EvalItem], root: str | Path) -> list[str]:
    """Return problems for source ids (expected or forbidden) missing under ``root``."""
    base = Path(root)
    problems: list[str] = []
    for item in items:
        referenced = [*item.expected_source_ids, *item.must_not_cite]
        for source_id in referenced:
            if not (base / source_id).is_file():
                problems.append(f"{item.id}: {source_id} not found under {base}")
    return problems
