"""Helpers shared by the chat integrations (Slack, Teams)."""

from __future__ import annotations

from pathlib import Path

import yaml

from ragkit.core.errors import ConfigError
from ragkit.core.models import PUBLIC_PRINCIPAL, ChatRequest, ChatResponse, Citation, User

DEFAULT_GROUPS = [PUBLIC_PRINCIPAL]
ERROR_MESSAGE = "Désolé, une erreur est survenue. Veuillez réessayer dans un instant."


def load_user_mapping(path: str | None) -> dict[str, list[str]]:
    """Mapping file (YAML or JSON): ``{"alice@corp.com": ["finance"], "*": ["public"]}``."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"User mapping file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"User mapping file must be a mapping: {p}")
    return {
        str(k).lower(): [str(g) for g in (v if isinstance(v, list) else [v])] for k, v in raw.items()
    }


def groups_for(identity: str, mapping: dict[str, list[str]]) -> list[str]:
    return list(mapping.get(identity.lower(), mapping.get("*", DEFAULT_GROUPS)))


def make_user(identity: str, mapping: dict[str, list[str]], *, name: str | None = None) -> User:
    """Integration users are never admins: admin rights come from the web/OIDC side only."""
    return User(
        id=identity,
        email=identity if "@" in identity else None,
        name=name,
        groups=groups_for(identity, mapping),
    )


async def ask(rag, question: str, user: User) -> ChatResponse:
    return await rag.answer(ChatRequest(question=question, stream=False), user)


def unique_citations(response: ChatResponse, limit: int = 5) -> list[Citation]:
    seen: set[str] = set()
    out: list[Citation] = []
    for c in sorted(response.citations, key=lambda c: c.index):
        key = f"{c.document_id}:{c.section_path}"
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= limit:
            break
    return out


def citation_label(c: Citation) -> str:
    parts = [c.title or "Source"]
    if c.version:
        parts.append(f"v{c.version}")
    if c.section_path:
        parts.append(c.section_path.split(" > ")[-1])
    return " · ".join(parts)
