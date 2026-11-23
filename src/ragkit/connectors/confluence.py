"""Confluence connector (Cloud with API token, Data Center with PAT).

Incremental sync uses ``lastmodified >= "yyyy-MM-dd HH:mm"`` CQL; a lightweight id listing of
every in-scope page is run on each sync so unchanged pages are reported SEEN and removed pages
are reconciled by the pipeline (``emits_deletes = False``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from html import escape
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import Field, model_validator

from ragkit.connectors._collab import (
    AclMapper,
    CollabConnector,
    CollabOptions,
    RetryState,
    SourceHTTPError,
    dedupe,
    dump_cursor,
    json_or_raise,
    load_cursor,
    parse_dt,
    parse_options,
    raise_for_status,
)
from ragkit.connectors._http import HttpClient
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, DocumentStatus, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

PAGE_EXPAND = (
    "body.{body},version,ancestors,space,history,metadata.labels"  # filled with body format
)
ATTACHMENT_EXPAND = "version,container,space,metadata.labels"
CONTAINER_EXPAND = "ancestors,space,metadata.labels"


class ConfluenceOptions(CollabOptions):
    deployment: Literal["cloud", "datacenter"] = "cloud"
    base_url: str
    email: str | None = None  # cloud: account email (basic auth with api_token)
    api_token: str | None = None
    pat: str | None = None  # datacenter: personal access token (Bearer)
    spaces: list[str] = Field(default_factory=list)  # space keys; empty = all visible spaces
    cql_extra: str | None = None
    include_attachments: bool = False
    include_archived: bool = False
    labels_as_metadata: bool = True
    obsolete_labels: list[str] = Field(default_factory=lambda: ["obsolete", "archived", "deprecated"])
    space_acl: dict[str, list[str]] = Field(default_factory=dict)
    fetch_restrictions: bool = True
    body_format: Literal["export_view", "storage"] = "export_view"
    page_size: int = Field(default=50, ge=1, le=200)
    overlap_minutes: int = Field(default=5, ge=0)  # re-read window absorbing clock/timezone skew
    cql_utc_offset_minutes: int = 0  # timezone of the API user, if not UTC
    verify_ssl: bool | str = True

    @model_validator(mode="after")
    def _check_auth(self) -> ConfluenceOptions:
        if not self.pat and not (self.email and self.api_token):
            raise ValueError(
                "authentication missing: set pat (Data Center) or email + api_token (Cloud)"
            )
        return self


def _cql_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


@register("connector", "confluence")
class ConfluenceConnector(CollabConnector):
    """Confluence pages (and optionally attachments) with page/ancestor read restrictions."""

    source_system = "confluence"
    emits_deletes = False

    def __init__(
        self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(config)
        self.opts = parse_options(ConfluenceOptions, config)
        o = self.opts
        self.acl = AclMapper(o)
        base = o.base_url.rstrip("/")
        if o.deployment == "cloud" and not urlparse(base).path.strip("/"):
            base += "/wiki"
        self.base_url = base
        self._origin = f"{urlparse(base).scheme}://{urlparse(base).netloc}"
        headers = {"Accept": "application/json"}
        auth = None
        if o.pat:
            headers["Authorization"] = f"Bearer {o.pat}"
        else:
            auth = (o.email or "", o.api_token or "")
        self.http = HttpClient(
            headers=headers,
            auth=auth,
            timeout=o.timeout,
            max_retries=o.max_retries,
            rate_limit_per_sec=o.rate_limit_per_sec,
            verify=o.verify_ssl,
            transport=transport,
        )
        self._restrictions: dict[str, list[str] | None] = {}
        self._containers: dict[str, dict[str, Any]] = {}

    async def aclose(self) -> None:
        await self.http.aclose()

    async def healthcheck(self) -> bool:
        try:
            await self._get("/rest/api/space", {"limit": 1})
        except ConnectorError as exc:
            log.warning("[%s] healthcheck failed: %s", self.name, exc)
            return False
        return True

    # ------------------------------------------------------------------ http

    def _abs(self, path: str) -> str:
        """Resolve an API-relative link (``_links.next`` / ``download``) against the site."""
        if path.startswith("http"):
            return path
        prefix = urlparse(self.base_url).path.rstrip("/")
        if prefix and path.startswith(prefix + "/"):
            return self._origin + path
        return self.base_url + path

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return json_or_raise(await self.http.get(self._abs(path), params=params))

    async def _search(
        self, cql: str, expand: str | None, limit: int
    ) -> AsyncIterator[dict[str, Any]]:
        first: dict[str, Any] = {"cql": cql, "limit": limit}
        if expand:
            first["expand"] = expand
        if self.opts.include_archived:
            first["includeArchivedSpaces"] = "true"
        params: dict[str, Any] | None = first
        path = "/rest/api/content/search"
        while True:
            data = await self._get(path, params)
            base = (data.get("_links") or {}).get("base") or self.base_url
            for item in data.get("results", []):
                item["_base"] = base
                yield item
            nxt = (data.get("_links") or {}).get("next")
            if not nxt or not data.get("results"):
                return
            path, params = nxt, None

    def _cql(self, kind: str, since: datetime | None) -> str:
        o = self.opts
        parts = [f"type = {kind}"]
        if o.spaces:
            parts.append("space in (" + ",".join(_cql_quote(s) for s in o.spaces) + ")")
        if o.cql_extra and kind == "page":
            parts.append(f"({o.cql_extra})")
        if since is not None:
            local = since - timedelta(minutes=o.overlap_minutes) + timedelta(minutes=o.cql_utc_offset_minutes)
            parts.append(f'lastmodified >= "{local:%Y-%m-%d %H:%M}"')
        return " AND ".join(parts)

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        state = load_cursor(cursor)
        started = datetime.now(UTC)
        since = parse_dt(state.get("since"))
        retry = RetryState(state.get("retry"))
        self._restrictions, self._containers = {}, {}
        kinds = ["page", *(["attachment"] if self.opts.include_attachments else [])]

        # Listing first: a failure here must abort before any partial answer is trusted.
        existing: set[str] = set()
        if since is not None:
            for kind in kinds:
                async for item in self._search(self._cql(kind, None), None, 100):
                    existing.add(str(item["id"]))

        handled: set[str] = set()
        for kind in kinds:
            async for item in self._search(self._cql(kind, since), self._expand(kind), self.opts.page_size):
                for event in await self._events_for(kind, item, retry):
                    handled.add(event.source_id)
                    yield event
        for sid in retry.pending():
            if sid in handled:
                continue
            for event in await self._retry(sid, retry):
                handled.add(event.source_id)
                yield event
        for sid in existing - handled:
            yield self._seen(sid)

        self._next_cursor = dump_cursor(
            {"v": 1, "since": started.isoformat(), "retry": retry.dump()}
        )

    def _expand(self, kind: str) -> str:
        if kind == "attachment":
            return ATTACHMENT_EXPAND
        return PAGE_EXPAND.format(body=self.opts.body_format)

    async def _retry(self, sid: str, retry: RetryState) -> list[ConnectorEvent]:
        kind = "attachment" if sid.startswith("att") else "page"
        try:
            item = await self._get(f"/rest/api/content/{sid}", {"expand": self._expand(kind)})
            item["_base"] = self.base_url
        except SourceHTTPError as exc:
            if exc.status in (403, 404):  # gone or hidden: the reconciliation removes it
                retry.succeeded(sid)
                return []
            retry.failed(sid)
            return [self._seen(sid)]
        except ConnectorError:
            retry.failed(sid)
            return [self._seen(sid)]
        return await self._events_for(kind, item, retry)

    async def _events_for(
        self, kind: str, item: dict[str, Any], retry: RetryState
    ) -> list[ConnectorEvent]:
        sid = str(item.get("id"))
        try:
            if kind == "attachment":
                doc = await self._attachment_document(item)
            else:
                doc = await self._page_document(item)
        except Exception as exc:  # one bad page must not abort the sync
            log.error("[%s] %s %s failed: %s", self.name, kind, sid, exc)
            retry.failed(sid)
            return [self._seen(sid)]  # keep the (stale) copy rather than let it be reconciled away
        retry.succeeded(sid)
        return [self._upsert(doc)] if doc else [self._seen(sid)]

    # ------------------------------------------------------------------ ACL

    async def _read_restrictions(self, content_id: str) -> list[str] | None:
        """Principals allowed by this node's own read restriction (None = unrestricted)."""
        if content_id in self._restrictions:
            return self._restrictions[content_id]
        data = await self._get(f"/rest/api/content/{content_id}/restriction/byOperation/read")
        restrictions = data.get("restrictions") or {}
        principals: list[str] = []
        for user in (restrictions.get("user") or {}).get("results", []):
            principals += self.acl.principals(
                "user",
                user.get("email"),
                user.get("accountId"),
                user.get("username"),
                user.get("userKey"),
            )
        for group in (restrictions.get("group") or {}).get("results", []):
            principals += self.acl.principals("group", group.get("name"), group.get("id"))
        result = dedupe(principals) or None
        self._restrictions[content_id] = result
        return result

    async def _acl(self, sid: str, chain_ids: list[str], space_key: str | None) -> list[str]:
        """Effective ACL: restrictions on the page and its ancestors, else the space ACL.

        When several levels restrict access the intersection is used (a reader must pass every
        level); if the levels cannot be compared the smallest set wins (fail closed).
        """
        if self.opts.fetch_restrictions:
            try:
                levels = [r for cid in chain_ids if (r := await self._read_restrictions(cid))]
            except ConnectorError as exc:
                self._warn_acl_unknown(sid, str(exc))
                return []
            if levels:
                common = [p for p in levels[0] if all(p in other for other in levels[1:])]
                return common or min(levels, key=len)
        return list(self.opts.space_acl.get(space_key or "", []))

    # ------------------------------------------------------------------ documents

    def _link(self, item: dict[str, Any], key: str = "webui") -> str | None:
        link = (item.get("_links") or {}).get(key)
        if not link:
            return None
        return link if link.startswith("http") else (item.get("_base") or self.base_url) + link

    def _status(self, item: dict[str, Any], labels: list[str]) -> DocumentStatus:
        o = self.opts
        obsolete = {x.lower() for x in o.obsolete_labels}
        if (
            item.get("status") in ("archived", "historical")
            or (item.get("space") or {}).get("status") == "archived"
            or any(label.lower() in obsolete for label in labels)
        ):
            return DocumentStatus.OBSOLETE
        return DocumentStatus.ACTIVE

    @staticmethod
    def _labels(item: dict[str, Any]) -> list[str]:
        results = ((item.get("metadata") or {}).get("labels") or {}).get("results", [])
        return [label["name"] for label in results if label.get("name")]

    async def _page_document(self, page: dict[str, Any]) -> SourceDocument:
        pid = str(page["id"])
        space = page.get("space") or {}
        ancestors = page.get("ancestors") or []
        body_key = self.opts.body_format
        body = (((page.get("body") or {}).get(body_key)) or {}).get("value") or ""
        title = page.get("title") or pid
        html = (
            f'<html><head><meta charset="utf-8"><title>{escape(title)}</title></head>'
            f"<body><h1>{escape(title)}</h1>{body}</body></html>"
        )
        labels = self._labels(page)
        version = page.get("version") or {}
        history = page.get("history") or {}
        creator = history.get("createdBy") or {}
        acl = await self._acl(pid, [pid, *(str(a["id"]) for a in ancestors)], space.get("key"))
        metadata: dict[str, Any] = {
            "kind": "page",
            "page_id": pid,
            "space_key": space.get("key"),
            "space": space.get("name"),
            "breadcrumb": " > ".join(a.get("title", "") for a in ancestors if a.get("title")),
            "version_number": version.get("number"),
            "last_modified_by": (version.get("by") or {}).get("displayName"),
            "created_at": history.get("createdDate"),
            "deployment": self.opts.deployment,
        }
        if self.opts.labels_as_metadata:
            metadata["labels"] = labels
        return SourceDocument(
            source_system=self.source_system,
            source_id=pid,
            title=title,
            content=html.encode("utf-8"),
            mime_type="text/html",
            filename=f"{title}.html",
            url=self._link(page),
            version=str(version["number"]) if version.get("number") is not None else None,
            status=self._status(page, labels),
            source_updated_at=parse_dt(version.get("when")),
            owner=creator.get("email") or creator.get("displayName") or creator.get("publicName"),
            acl=acl,
            metadata=metadata,
        )

    async def _container(self, container_id: str) -> dict[str, Any]:
        if container_id not in self._containers:
            self._containers[container_id] = await self._get(
                f"/rest/api/content/{container_id}", {"expand": CONTAINER_EXPAND}
            )
        return self._containers[container_id]

    async def _attachment_document(self, att: dict[str, Any]) -> SourceDocument | None:
        sid = str(att["id"])
        ext = att.get("extensions") or {}
        size = int(ext.get("fileSize") or 0)
        if size > self.opts.max_bytes:
            log.info("[%s] skipping attachment %s: larger than max_file_mb", self.name, att.get("title"))
            return None
        download = (att.get("_links") or {}).get("download")
        if not download:
            return None
        parent_id = str((att.get("container") or {}).get("id") or "")
        parent = await self._container(parent_id) if parent_id else {}
        space = parent.get("space") or att.get("space") or {}
        resp = await self.http.get(self._abs(download))
        raise_for_status(resp)
        chain = [parent_id, *(str(a["id"]) for a in parent.get("ancestors") or [])] if parent_id else []
        acl = await self._acl(sid, chain, space.get("key"))
        version = att.get("version") or {}
        labels = self._labels(parent)
        title = att.get("title") or sid
        return SourceDocument(
            source_system=self.source_system,
            source_id=sid,
            title=title,
            content=resp.content,
            mime_type=ext.get("mediaType") or "application/octet-stream",
            filename=title,
            url=self._link(parent) or self._abs(download),
            version=str(version["number"]) if version.get("number") is not None else None,
            status=self._status(parent, labels),
            source_updated_at=parse_dt(version.get("when")),
            owner=(version.get("by") or {}).get("email") or (version.get("by") or {}).get("displayName"),
            acl=acl,
            metadata={
                "kind": "attachment",
                "parent_page_id": parent_id,
                "parent_title": parent.get("title"),
                "space_key": space.get("key"),
                "space": space.get("name"),
                "breadcrumb": " > ".join(
                    a.get("title", "") for a in [*(parent.get("ancestors") or []), parent] if a.get("title")
                ),
                "deployment": self.opts.deployment,
            },
        )
