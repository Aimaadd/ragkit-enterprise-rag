"""SharePoint Online (and OneDrive, see ``onedrive.py``) connector over Microsoft Graph.

Documents come from drive delta queries (one ``deltaLink`` per drive kept in the cursor),
which also report deletions. Permissions are read per item and mapped to principals.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, ClassVar
from urllib.parse import quote, unquote, urlparse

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
    extension_of,
    guess_mime,
    load_cursor,
    normalize_extensions,
    parse_dt,
    parse_options,
)
from ragkit.connectors._msgraph import (
    GRAPH_BASE_URL,
    GraphAuth,
    GraphClient,
    TokenProvider,
    map_permissions,
)
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, DocumentStatus, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)


class GraphOptions(CollabOptions):
    """Options shared by SharePoint and OneDrive."""

    tenant_id: str = ""
    client_id: str = ""
    client_secret: str | None = None
    certificate_path: str | None = None  # PEM private key
    certificate_thumbprint: str | None = None
    certificate_passphrase: str | None = None
    authority: str | None = None  # sovereign clouds; default login.microsoftonline.com/<tenant>
    graph_base_url: str = GRAPH_BASE_URL

    drive_names: list[str] = Field(default_factory=list)  # empty = all document libraries
    include_folders: list[str] = Field(default_factory=list)  # path prefixes inside a drive
    include_extensions: list[str] = Field(default_factory=list)
    fetch_permissions: bool = True


class SharePointOptions(GraphOptions):
    site_urls: list[str] = Field(default_factory=list)
    site_ids: list[str] = Field(default_factory=list)
    include_pages: bool = False
    pages_acl: list[str] = Field(default_factory=list)  # principals for site pages
    users: list[str] = Field(default_factory=list)  # OneDrive drives (UPN) next to sites

    @model_validator(mode="after")
    def _need_target(self) -> SharePointOptions:
        if not (self.site_urls or self.site_ids or self.users):
            raise ValueError("set at least one of site_urls, site_ids, users")
        return self


@dataclass(frozen=True)
class GraphDrive:
    id: str
    name: str
    site_id: str | None
    site_name: str
    site_url: str | None


@dataclass(frozen=True)
class GraphSite:
    id: str
    name: str
    web_url: str | None


def _strip_root(parent_path: str) -> str:
    """'/drives/b!1/root:/Docs/HR' -> '/Docs/HR' ('' for the drive root)."""
    rest = parent_path.split("root:", 1)[1] if "root:" in parent_path else parent_path
    return unquote(rest).rstrip("/")


def _norm_folder(path: str) -> str:
    return "/" + path.strip().strip("/").lower() if path.strip().strip("/") else ""


@register("connector", "sharepoint")
class SharePointConnector(CollabConnector):
    """SharePoint document libraries (+ optional site pages) through Microsoft Graph."""

    source_system = "sharepoint"
    emits_deletes = True
    options_model: ClassVar[type[GraphOptions]] = SharePointOptions

    def __init__(
        self,
        config: ConnectorConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        token_provider: TokenProvider | None = None,
    ):
        super().__init__(config)
        self.opts: Any = parse_options(self.options_model, config)
        self.acl = AclMapper(self.opts)
        o = self.opts
        if token_provider is None:
            if not (o.tenant_id and o.client_id):
                raise ConnectorError(f"Connector '{config.name}': tenant_id and client_id required")
            if not (o.client_secret or (o.certificate_path and o.certificate_thumbprint)):
                raise ConnectorError(
                    f"Connector '{config.name}': set client_secret or "
                    "certificate_path + certificate_thumbprint"
                )
            token_provider = GraphAuth(
                tenant_id=o.tenant_id,
                client_id=o.client_id,
                client_secret=o.client_secret,
                certificate_path=o.certificate_path,
                certificate_thumbprint=o.certificate_thumbprint,
                certificate_passphrase=o.certificate_passphrase,
                authority=o.authority,
            ).token
        self.graph = GraphClient(
            token_provider,
            base_url=o.graph_base_url,
            transport=transport,
            timeout=o.timeout,
            max_retries=o.max_retries,
            rate_limit_per_sec=o.rate_limit_per_sec,
        )
        self._extensions = normalize_extensions(o.include_extensions)
        self._folders = [f for f in (_norm_folder(p) for p in o.include_folders) if f]
        self._folder_cache: dict[tuple[str, str], str] = {}

    async def aclose(self) -> None:
        await self.graph.aclose()

    async def healthcheck(self) -> bool:
        try:
            if self.opts.users:
                await self.graph.get(f"/users/{quote(self.opts.users[0])}/drive")
            else:
                await self._resolve_sites_first()
        except ConnectorError as exc:
            log.warning("[%s] healthcheck failed: %s", self.name, exc)
            return False
        return True

    async def _resolve_sites_first(self) -> GraphSite:
        o = self.opts
        if o.site_ids:
            return await self._site_by_ref(o.site_ids[0])
        return await self._site_by_url(o.site_urls[0])

    # ------------------------------------------------------------------ discovery

    async def _site_by_ref(self, site_id: str) -> GraphSite:
        data = await self.graph.get(f"/sites/{site_id}")
        return GraphSite(data["id"], data.get("displayName") or data.get("name", ""), data.get("webUrl"))

    async def _site_by_url(self, url: str) -> GraphSite:
        parsed = urlparse(url if "//" in url else f"https://{url}")
        path = parsed.path.rstrip("/")
        ref = f"{parsed.netloc}:{path}" if path else parsed.netloc
        data = await self.graph.get(f"/sites/{ref}")
        return GraphSite(data["id"], data.get("displayName") or data.get("name", ""), data.get("webUrl"))

    async def _discover(self) -> tuple[list[GraphSite], list[GraphDrive]]:
        o = self.opts
        sites: list[GraphSite] = []
        drives: list[GraphDrive] = []
        errors: list[str] = []
        wanted = {n.lower() for n in o.drive_names}

        targets: list[tuple[str, Any]] = [("id", s) for s in getattr(o, "site_ids", [])]
        targets += [("url", u) for u in getattr(o, "site_urls", [])]
        for how, ref in targets:
            try:
                site = await (self._site_by_ref(ref) if how == "id" else self._site_by_url(ref))
                sites.append(site)
                async for page in self.graph.paged(f"/sites/{site.id}/drives"):
                    for d in page.get("value", []):
                        if d.get("driveType", "documentLibrary") != "documentLibrary":
                            continue
                        if wanted and d.get("name", "").lower() not in wanted:
                            continue
                        drives.append(GraphDrive(d["id"], d.get("name", ""), site.id, site.name, site.web_url))
            except ConnectorError as exc:
                log.error("[%s] cannot read site %s: %s", self.name, ref, exc)
                errors.append(str(exc))
        for upn in getattr(o, "users", []):
            try:
                d = await self.graph.get(f"/users/{quote(upn)}/drive")
                drives.append(GraphDrive(d["id"], d.get("name", "OneDrive"), None, upn, d.get("webUrl")))
            except ConnectorError as exc:
                log.error("[%s] cannot read OneDrive of %s: %s", self.name, upn, exc)
                errors.append(str(exc))
        if not sites and not drives and errors:
            raise ConnectorError(f"No SharePoint/OneDrive target reachable: {errors[0]}")
        if not drives:
            log.warning("[%s] no document library matched (drive_names=%s)", self.name, o.drive_names)
        return sites, drives

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        state = load_cursor(cursor)
        retry = RetryState(state.get("retry"))
        new_state: dict[str, Any] = {
            "v": 1,
            "drives": dict(state.get("drives") or {}),
            "pages": dict(state.get("pages") or {}),
        }
        self._folder_cache = {}
        sites, drives = await self._discover()

        for drive in drives:
            async for event in self._sync_drive(drive, new_state, state, retry):
                yield event

        if getattr(self.opts, "include_pages", False):
            for site in sites:
                async for event in self._sync_pages(site, new_state):
                    yield event

        new_state["retry"] = retry.dump()
        self._next_cursor = dump_cursor(new_state)

    async def _sync_drive(
        self,
        drive: GraphDrive,
        new_state: dict[str, Any],
        old_state: dict[str, Any],
        retry: RetryState,
    ) -> AsyncIterator[ConnectorEvent]:
        delta_link: str | None = (old_state.get("drives") or {}).get(drive.id)
        incremental = delta_link is not None
        url = delta_link or f"/drives/{drive.id}/root/delta"
        resynced = False
        while True:
            final_link: str | None = None
            try:
                async for page in self.graph.paged(url):
                    for item in page.get("value", []):
                        for event in await self._item_events(drive, item, incremental, retry):
                            yield event
                    final_link = page.get("@odata.deltaLink") or final_link
            except ConnectorError as exc:
                if getattr(exc, "status", None) == 410 and incremental and not resynced:
                    # Delta token expired: enumerate again from scratch.
                    log.warning("[%s] delta token expired for drive %s: full resync", self.name, drive.name)
                    url, incremental, resynced = f"/drives/{drive.id}/root/delta", False, True
                    new_state["drives"].pop(drive.id, None)
                    continue
                log.error("[%s] drive %s sync failed: %s", self.name, drive.name, exc)
                return
            break
        if final_link:
            new_state["drives"][drive.id] = final_link
        else:
            log.warning("[%s] no deltaLink returned for drive %s", self.name, drive.name)

        for sid in retry.pending():
            drive_id, _, item_id = sid.partition(":")
            if drive_id != drive.id:
                continue
            for event in await self._retry_item(drive, item_id, sid, retry):
                yield event

    async def _retry_item(
        self, drive: GraphDrive, item_id: str, sid: str, retry: RetryState
    ) -> list[ConnectorEvent]:
        try:
            item = await self.graph.get(f"/drives/{drive.id}/items/{item_id}")
        except SourceHTTPError as exc:
            if exc.status == 404:
                retry.succeeded(sid)
                return [self._delete(sid)]
            retry.failed(sid)
            return []
        except ConnectorError:
            retry.failed(sid)
            return []
        return await self._item_events(drive, item, True, retry)

    async def _item_events(
        self, drive: GraphDrive, item: dict[str, Any], incremental: bool, retry: RetryState
    ) -> list[ConnectorEvent]:
        sid = f"{drive.id}:{item.get('id', '')}"
        if "deleted" in item:
            if "folder" in item:
                return []  # descendants are not reported by Graph; see docs/connectors/sharepoint.md
            retry.succeeded(sid)
            return [self._delete(sid)]
        if "file" not in item:  # folders, notebooks
            return []
        try:
            name = item.get("name") or item["id"]
            folder = await self._item_folder(drive, item)
            if not self._in_scope(name, folder, item.get("size")):
                retry.succeeded(sid)
                # An item that left the scope (moved / renamed / grew) must disappear from the index.
                return [self._delete(sid)] if incremental else []
            content = await self.graph.get_bytes(f"/drives/{drive.id}/items/{item['id']}/content")
            if len(content) > self.opts.max_bytes:
                retry.succeeded(sid)
                return [self._delete(sid)] if incremental else []
            acl = await self._item_acl(drive, item, sid)
            doc = self._document(drive, item, sid, name, folder, content, acl)
        except Exception as exc:  # one bad item must not abort the sync
            log.error("[%s] item %s failed: %s", self.name, sid, exc)
            retry.failed(sid)
            return []
        retry.succeeded(sid)
        return [self._upsert(doc)]

    # ------------------------------------------------------------------ items

    def _in_scope(self, name: str, folder: str, size: int | None) -> bool:
        if self._extensions is not None and extension_of(name) not in self._extensions:
            return False
        if size is not None and size > self.opts.max_bytes:
            log.info("[%s] skipping %s/%s: %d bytes > max_file_mb", self.name, folder, name, size)
            return False
        if self._folders:
            low = folder.lower() or "/"
            return any(low == f or low.startswith(f + "/") for f in self._folders)
        return True

    async def _item_folder(self, drive: GraphDrive, item: dict[str, Any]) -> str:
        parent = item.get("parentReference") or {}
        if parent.get("path") is not None:
            return _strip_root(parent["path"])
        return await self._folder_path(drive, parent["id"]) if parent.get("id") else ""

    async def _folder_path(self, drive: GraphDrive, folder_id: str) -> str:
        """Delta results omit parentReference.path: rebuild it from the parent chain (cached)."""
        key = (drive.id, folder_id)
        if key in self._folder_cache:
            return self._folder_cache[key]
        path = ""
        try:
            data = await self.graph.get(
                f"/drives/{drive.id}/items/{folder_id}", {"$select": "id,name,parentReference,root"}
            )
            if "root" not in data:
                parent = data.get("parentReference") or {}
                if parent.get("path") is not None:
                    base = _strip_root(parent["path"])
                elif parent.get("id"):
                    base = await self._folder_path(drive, parent["id"])
                else:
                    base = ""
                path = f"{base}/{data.get('name', '')}"
        except ConnectorError as exc:
            log.warning("[%s] cannot resolve folder %s: %s", self.name, folder_id, exc)
        self._folder_cache[key] = path
        return path

    async def _item_acl(self, drive: GraphDrive, item: dict[str, Any], sid: str) -> list[str]:
        if not self.opts.fetch_permissions:
            return []
        try:
            perms: list[dict[str, Any]] = []
            async for page in self.graph.paged(f"/drives/{drive.id}/items/{item['id']}/permissions"):
                perms += page.get("value", [])
        except ConnectorError as exc:
            self._warn_acl_unknown(sid, str(exc))
            return []
        acl = map_permissions(perms, self.acl, self.opts.anonymous_principal)
        if not acl:
            self._warn_acl_unknown(sid, "no mappable permission")
        return acl

    def _document(
        self,
        drive: GraphDrive,
        item: dict[str, Any],
        sid: str,
        name: str,
        folder: str,
        content: bytes,
        acl: list[str],
    ) -> SourceDocument:
        created_by = (item.get("createdBy") or {}).get("user") or {}
        mime = (item.get("file") or {}).get("mimeType") or guess_mime(name)
        etag = (item.get("eTag") or item.get("cTag") or "").strip('"') or None
        stem = name.rsplit(".", 1)[0] if "." in name else name
        return SourceDocument(
            source_system=self.source_system,
            source_id=sid,
            title=stem,
            content=content,
            mime_type=mime,
            filename=name,
            url=item.get("webUrl"),
            version=etag,
            source_updated_at=parse_dt(item.get("lastModifiedDateTime")),
            owner=created_by.get("email") or created_by.get("displayName"),
            acl=acl,
            metadata={
                "site": drive.site_name,
                "site_url": drive.site_url,
                "drive": drive.name,
                "drive_id": drive.id,
                "item_id": item.get("id"),
                "folder": folder or "/",
                "path": f"{folder}/{name}",
            },
        )

    # ------------------------------------------------------------------ site pages

    async def _sync_pages(self, site: GraphSite, state: dict[str, Any]) -> AsyncIterator[ConnectorEvent]:
        old: dict[str, str] = dict((state.get("pages") or {}).get(site.id) or {})
        current: dict[str, str] = {}
        base = f"/sites/{site.id}/pages"
        try:
            listing: list[dict[str, Any]] = []
            async for page in self.graph.paged(f"{base}/microsoft.graph.sitePage"):
                listing += page.get("value", [])
        except ConnectorError as exc:
            log.warning("[%s] cannot list pages of %s (needs Sites.Read.All): %s", self.name, site.name, exc)
            return

        pages_acl = list(getattr(self.opts, "pages_acl", []))
        if not pages_acl and listing:
            self._warn_acl_unknown(f"{site.id}:pages", "site pages carry no per-page permissions")
        for page in listing:
            pid = page["id"]
            sid = f"{site.id}:page:{pid}"
            modified = page.get("lastModifiedDateTime") or ""
            current[pid] = modified
            if old.get(pid) == modified:
                yield self._seen(sid)
                continue
            try:
                full = await self.graph.get(
                    f"{base}/{pid}/microsoft.graph.sitePage", {"$expand": "canvasLayout"}
                )
                doc = self._page_document(site, sid, full, pages_acl)
            except Exception as exc:
                log.error("[%s] page %s failed: %s", self.name, sid, exc)
                current[pid] = old.get(pid, "")  # retried next sync
                continue
            yield self._upsert(doc)
        for pid in old.keys() - current.keys():
            yield self._delete(f"{site.id}:page:{pid}")
        state.setdefault("pages", {})[site.id] = current

    def _page_document(
        self, site: GraphSite, sid: str, page: dict[str, Any], acl: list[str]
    ) -> SourceDocument:
        title = page.get("title") or page.get("name") or sid
        html = f"<html><head><title>{_esc(title)}</title></head><body><h1>{_esc(title)}</h1>"
        html += "".join(_page_text_parts(page.get("canvasLayout") or {})) + "</body></html>"
        level = (page.get("publishingState") or {}).get("level", "published")
        created_by = (page.get("createdBy") or {}).get("user") or {}
        return SourceDocument(
            source_system=self.source_system,
            source_id=sid,
            title=title,
            content=html.encode("utf-8"),
            mime_type="text/html",
            filename=page.get("name"),
            url=page.get("webUrl"),
            version=(page.get("publishingState") or {}).get("versionId"),
            status=DocumentStatus.ACTIVE if level == "published" else DocumentStatus.DRAFT,
            source_updated_at=parse_dt(page.get("lastModifiedDateTime")),
            owner=created_by.get("email") or created_by.get("displayName"),
            acl=dedupe(acl),
            metadata={
                "site": site.name,
                "site_url": site.web_url,
                "kind": "site_page",
                "path": f"/SitePages/{page.get('name', '')}",
            },
        )


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _page_text_parts(canvas: dict[str, Any]) -> list[str]:
    parts: list[str] = []

    def webparts(container: dict[str, Any]) -> None:
        for wp in container.get("webparts", []):
            if wp.get("@odata.type", "").endswith("textWebPart") and wp.get("innerHtml"):
                parts.append(wp["innerHtml"])

    for section in canvas.get("horizontalSections", []):
        for column in section.get("columns", []):
            webparts(column)
    webparts(canvas.get("verticalSection") or {})
    return parts
