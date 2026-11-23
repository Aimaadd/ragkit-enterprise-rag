"""Zendesk Help Center connector: articles as markdown documents.

Every sync pages through the article listing (cursor pagination). Articles whose
``updated_at``/``edited_at`` is newer than the cursor are UPSERT, the others SEEN, so deletions
are reconciled by the pipeline (``emits_deletes`` is False). Category > section is rendered as a
breadcrumb in the document and stored in the metadata.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any, ClassVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ragkit.connectors._common import (
    LocalConnector,
    decode_json_cursor,
    encode_json_cursor,
    parse_options,
)
from ragkit.connectors._http import HttpClient
from ragkit.connectors._markdown import MarkdownDoc, html_to_markdown, parse_datetime
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import PUBLIC_PRINCIPAL, ConnectorEvent, DocumentStatus, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)


class ZendeskOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subdomain: str | None = None  # https://<subdomain>.zendesk.com
    base_url: str | None = None  # overrides subdomain (custom host / tests)
    email: str | None = None
    api_token: str | None = None
    oauth_token: str | None = None
    locales: list[str] = Field(default_factory=list)  # empty: every article, source locale
    outdated_labels: list[str] = Field(default_factory=lambda: ["outdated", "obsolete"])
    user_segment_acl: dict[str, list[str]] = Field(default_factory=dict)  # segment id -> principals
    page_size: int = Field(100, ge=1, le=100)
    rate_limit_per_sec: float | None = None
    verify_ssl: bool = True

    @model_validator(mode="after")
    def _check(self) -> ZendeskOptions:
        if not (self.subdomain or self.base_url):
            raise ValueError("set `subdomain` (or `base_url`)")
        if not self.oauth_token and not (self.email and self.api_token):
            raise ValueError("set `email` + `api_token`, or `oauth_token`")
        return self


@register("connector", "zendesk")
class ZendeskConnector(LocalConnector):
    """Zendesk Help Center articles."""

    source_system: ClassVar[str] = "zendesk"
    emits_deletes: ClassVar[bool] = False

    def __init__(
        self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(config)
        self.opts = parse_options(ZendeskOptions, config)
        self.base_url = (self.opts.base_url or f"https://{self.opts.subdomain}.zendesk.com").rstrip("/")
        o = self.opts
        self._http = HttpClient(
            self.base_url,
            headers={"Accept": "application/json"}
            | ({"Authorization": f"Bearer {o.oauth_token}"} if o.oauth_token else {}),
            auth=None if o.oauth_token else (f"{o.email}/token", str(o.api_token)),
            rate_limit_per_sec=o.rate_limit_per_sec,
            verify=o.verify_ssl,
            transport=transport,
        )
        self._taxonomy: dict[str, tuple[dict[int, dict[str, Any]], dict[int, str]]] = {}

    async def aclose(self) -> None:
        await self._http.aclose()

    async def healthcheck(self) -> bool:
        try:
            resp = await self._http.get(
                "/api/v2/help_center/articles.json", params={"page[size]": 1}
            )
            return resp.is_success
        except ConnectorError:
            return False

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        self._taxonomy = {}
        since = parse_datetime(decode_json_cursor(cursor).get("since"))
        max_seen, floor = since, None
        started = datetime.now().astimezone()
        locales: list[str | None] = [*self.opts.locales] or [None]
        for locale in locales:
            path = "/api/v2/help_center/" + (f"{locale}/" if locale else "") + "articles.json"
            async for art in self._list(path, "articles"):
                source_id = f"{art.get('id')}:{art.get('locale') or locale or ''}"
                updated = _last_change(art)
                if since and updated and updated <= since:
                    yield self._seen(source_id)
                    continue
                try:
                    event = self._upsert(await self._document(art, locale))
                except Exception as exc:
                    log.error("zendesk %s: skipping article %s: %s", self.name, source_id, exc)
                    event = self._seen(source_id)  # keep what is indexed, retry next sync
                    if updated and (floor is None or updated < floor):
                        floor = updated
                else:
                    if updated and (max_seen is None or updated > max_seen):
                        max_seen = updated
                yield event
        next_since = max_seen or started
        if floor and floor < next_since:
            next_since = floor
        self._next_cursor = encode_json_cursor({"since": next_since.isoformat()})

    async def _list(self, path: str, key: str) -> AsyncIterator[dict[str, Any]]:
        """Cursor pagination (``links.next`` while ``meta.has_more``), legacy ``next_page`` too."""
        url: str | None = path
        params: dict[str, Any] | None = {"page[size]": self.opts.page_size}
        while url:
            data = await self._http.get_json(url, params=params)
            for item in data.get(key) or []:
                yield item
            links, meta = data.get("links") or {}, data.get("meta") or {}
            if meta.get("has_more") and links.get("next"):
                url = str(links["next"])
            else:
                url = data.get("next_page") or None
            params = None  # next URLs are complete

    async def _names(self, locale: str) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
        """(sections by id, category names by id) for a locale, cached for the sync."""
        if locale not in self._taxonomy:
            sections: dict[int, dict[str, Any]] = {}
            categories: dict[int, str] = {}
            try:
                async for s in self._list(f"/api/v2/help_center/{locale}/sections.json", "sections"):
                    sections[s["id"]] = s
                async for c in self._list(
                    f"/api/v2/help_center/{locale}/categories.json", "categories"
                ):
                    categories[c["id"]] = str(c.get("name") or "")
            except ConnectorError as exc:
                log.warning("zendesk %s: no sections/categories for %s: %s", self.name, locale, exc)
            self._taxonomy[locale] = (sections, categories)
        return self._taxonomy[locale]

    # ------------------------------------------------------------------ documents

    async def _document(self, art: dict[str, Any], listed_locale: str | None) -> SourceDocument:
        locale = str(art.get("locale") or listed_locale or "")
        sections, categories = await self._names(locale) if locale else ({}, {})
        section = sections.get(art.get("section_id") or 0) or {}
        section_name = str(section.get("name") or "") or None
        category_name = categories.get(section.get("category_id") or 0) or None
        breadcrumb = " > ".join(p for p in (category_name, section_name) if p)
        labels = [str(label) for label in art.get("label_names") or []]
        title = str(art.get("title") or art.get("name") or f"Article {art.get('id')}")
        updated = _last_change(art)

        md = MarkdownDoc(title).table(
            [
                ("Fil d'Ariane", breadcrumb),
                ("Langue", locale),
                ("Étiquettes", labels),
                ("Mis à jour", updated.isoformat() if updated else None),
            ]
        )
        md.add(html_to_markdown(art.get("body"), heading_offset=1))

        metadata = self._merge_metadata(
            {
                "article_id": art.get("id"),
                "locale": locale or None,
                "category": category_name,
                "category_id": section.get("category_id"),
                "section": section_name,
                "section_id": art.get("section_id"),
                "breadcrumb": breadcrumb or None,
                "labels": labels,
                "promoted": art.get("promoted") or None,
                "draft": art.get("draft") or None,
                "outdated": art.get("outdated") or None,
            }
        )
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{art['id']}:{locale}",
            title=title,
            content=md.encode(),
            mime_type="text/markdown",
            filename=f"zendesk-{art['id']}-{locale or 'x'}.md",
            url=art.get("html_url"),
            version=str(art.get("edited_at") or art.get("updated_at") or ""),
            status=self._status(art, labels),
            owner=str(art["author_id"]) if art.get("author_id") else None,
            language=locale.split("-")[0].lower() or None,
            acl=self._acl(art),
            source_updated_at=updated,
            metadata={k: v for k, v in metadata.items() if v not in (None, "", [])},
        )

    def _status(self, art: dict[str, Any], labels: list[str]) -> DocumentStatus:
        if art.get("draft"):
            return DocumentStatus.DRAFT
        outdated = {label.lower() for label in self.opts.outdated_labels}
        if art.get("outdated") or any(label.lower() in outdated for label in labels):
            return DocumentStatus.OBSOLETE
        return DocumentStatus.ACTIVE

    def _acl(self, art: dict[str, Any]) -> list[str]:
        """No user segment = visible to everyone. Unmapped segments are never made public."""
        segments = [str(s) for s in art.get("user_segment_ids") or []] or (
            [str(art["user_segment_id"])] if art.get("user_segment_id") else []
        )
        if not segments:
            return [PUBLIC_PRINCIPAL]
        acl: list[str] = []
        for seg in segments:
            acl += self.opts.user_segment_acl.get(seg) or [f"zendesk-segment:{seg}"]
        return list(dict.fromkeys(acl))


def _last_change(art: dict[str, Any]) -> datetime | None:
    stamps = [parse_datetime(art.get("updated_at")), parse_datetime(art.get("edited_at"))]
    valid = [s for s in stamps if s]
    return max(valid) if valid else None
