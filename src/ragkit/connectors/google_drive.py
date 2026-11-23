"""Google Drive connector (Drive v3 REST, service account, shared drives, changes feed).

First sync lists every file of each scope after reading the ``startPageToken``; later
syncs replay the ``changes`` feed (removed / trashed files become DELETE events).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import Field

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
from ragkit.connectors._google import GoogleAuth
from ragkit.connectors._http import HttpClient
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

DRIVE_API = "https://www.googleapis.com/drive/v3"
FOLDER = "application/vnd.google-apps.folder"
GOOGLE_APPS = "application/vnd.google-apps."

EXPORT_ALIASES = {
    "html": "text/html",
    "txt": "text/plain",
    "csv": "text/csv",
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
EXPORT_EXTENSIONS = {mime: f".{alias}" for alias, mime in EXPORT_ALIASES.items()}
DEFAULT_EXPORTS = {
    GOOGLE_APPS + "document": "text/html",
    GOOGLE_APPS + "spreadsheet": "text/csv",
    GOOGLE_APPS + "presentation": "text/plain",
}

FILE_FIELDS = (
    "id,name,mimeType,modifiedTime,version,size,webViewLink,parents,trashed,driveId,"
    "owners(emailAddress,displayName)"
)
RESYNC_STATUSES = {400, 404, 410}


class GoogleDriveOptions(CollabOptions):
    credentials_file: str | None = None
    credentials_json: str | dict[str, Any] | None = None
    subject: str | None = None  # domain-wide delegation: user to impersonate
    drive_ids: list[str] = Field(default_factory=list)  # shared drives
    folder_ids: list[str] = Field(default_factory=list)  # restrict to these folders (recursive)
    include_mime_types: list[str] = Field(default_factory=list)  # original types; empty = all
    export_formats: dict[str, str] = Field(default_factory=dict)  # 'document': 'docx', ...
    fetch_permissions: bool = True
    page_size: int = Field(default=200, ge=1, le=1000)
    api_base_url: str = DRIVE_API


@dataclass(frozen=True)
class _Scope:
    key: str  # cursor key
    drive_id: str | None = None
    folder_ids: tuple[str, ...] = ()


@register("connector", "google_drive")
class GoogleDriveConnector(CollabConnector):
    """Google Drive / shared drives / folders."""

    source_system = "google_drive"
    emits_deletes = True

    def __init__(
        self,
        config: ConnectorConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        token_provider: Any = None,
    ):
        super().__init__(config)
        self.opts = parse_options(GoogleDriveOptions, config)
        o = self.opts
        self.acl = AclMapper(o)
        if token_provider is None:
            token_provider = GoogleAuth(
                credentials_file=o.credentials_file,
                credentials_json=o.credentials_json,
                subject=o.subject,
            ).token

        async def auth_headers() -> dict[str, str]:
            return {"Authorization": f"Bearer {await token_provider()}"}

        self.api = o.api_base_url.rstrip("/")
        self.http = HttpClient(
            auth_headers=auth_headers,
            timeout=o.timeout,
            max_retries=o.max_retries,
            rate_limit_per_sec=o.rate_limit_per_sec,
            transport=transport,
        )
        self._exports = self._build_exports(o.export_formats)
        self._mime_filter = set(o.include_mime_types) or None
        self._folders: dict[str, dict[str, Any]] = {}
        self._drive_names: dict[str, str] = {}

    @staticmethod
    def _build_exports(overrides: dict[str, str]) -> dict[str, str]:
        exports = dict(DEFAULT_EXPORTS)
        for key, value in overrides.items():
            google_mime = key if "/" in key else GOOGLE_APPS + key
            exports[google_mime] = EXPORT_ALIASES.get(value.lower().lstrip("."), value)
        return exports

    async def aclose(self) -> None:
        await self.http.aclose()

    async def healthcheck(self) -> bool:
        try:
            await self._get("/about", {"fields": "user(emailAddress)"})
        except ConnectorError as exc:
            log.warning("[%s] healthcheck failed: %s", self.name, exc)
            return False
        return True

    # ------------------------------------------------------------------ http

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return json_or_raise(await self.http.get(f"{self.api}{path}", params=params))

    async def _get_bytes(self, path: str, params: dict[str, Any]) -> bytes:
        resp = await self.http.get(f"{self.api}{path}", params=params)
        raise_for_status(resp)
        return resp.content

    # ------------------------------------------------------------------ scopes

    def _scopes(self) -> list[_Scope]:
        o = self.opts
        scopes = [_Scope(f"drive:{d}", drive_id=d) for d in o.drive_ids]
        if o.folder_ids:
            scopes.append(_Scope("folders", folder_ids=tuple(o.folder_ids)))
        return scopes or [_Scope("user")]

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        state = load_cursor(cursor)
        tokens: dict[str, str] = dict(state.get("tokens") or {})
        retry = RetryState(state.get("retry"))
        self._folders = {}
        errors: list[str] = []

        scopes = self._scopes()
        for scope in scopes:
            try:
                async for event in self._sync_scope(scope, tokens, retry):
                    yield event
            except ConnectorError as exc:
                log.error("[%s] scope %s failed: %s", self.name, scope.key, exc)
                errors.append(str(exc))
        if len(errors) == len(scopes):
            raise ConnectorError(f"Google Drive sync failed: {errors[0]}")
        async for event in self._retry_pending(scopes, retry):
            yield event
        self._next_cursor = dump_cursor({"v": 1, "tokens": tokens, "retry": retry.dump()})

    async def _sync_scope(
        self, scope: _Scope, tokens: dict[str, str], retry: RetryState
    ) -> AsyncIterator[ConnectorEvent]:
        token = tokens.get(scope.key)
        if token is not None:
            try:
                async for event in self._replay_changes(scope, token, tokens, retry):
                    yield event
                return
            except SourceHTTPError as exc:
                if exc.status not in RESYNC_STATUSES:
                    raise
                log.warning("[%s] change token of %s rejected (%s): full resync", self.name, scope.key, exc.status)
        # The start token is read BEFORE listing so edits made while listing are replayed later.
        new_token = (await self._get("/changes/startPageToken", self._scope_params(scope, {})))["startPageToken"]
        async for event in self._list_scope(scope, retry):
            yield event
        tokens[scope.key] = new_token

    def _scope_params(self, scope: _Scope, params: dict[str, Any]) -> dict[str, Any]:
        params = {**params, "supportsAllDrives": "true"}
        if scope.drive_id:
            params["driveId"] = scope.drive_id
        return params

    # ------------------------------------------------------------------ full listing

    async def _list_scope(self, scope: _Scope, retry: RetryState) -> AsyncIterator[ConnectorEvent]:
        if scope.folder_ids:
            seen: set[str] = set()
            queue = list(scope.folder_ids)
            while queue:
                folder = queue.pop(0)
                if folder in seen:
                    continue
                seen.add(folder)
                async for f in self._list_files(f"'{folder}' in parents and trashed = false", None):
                    if f.get("mimeType") == FOLDER:
                        queue.append(f["id"])
                    else:
                        for event in await self._file_events([scope], f, incremental=False, retry=retry):
                            yield event
            return
        q = f"trashed = false and mimeType != '{FOLDER}'"
        async for f in self._list_files(q, scope.drive_id):
            for event in await self._file_events([scope], f, incremental=False, retry=retry):
                yield event

    async def _list_files(self, q: str, drive_id: str | None) -> AsyncIterator[dict[str, Any]]:
        params: dict[str, Any] = {
            "q": q,
            "pageSize": self.opts.page_size,
            "fields": f"nextPageToken,files({FILE_FIELDS})",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
            "corpora": "drive" if drive_id else "user",
        }
        if drive_id:
            params["driveId"] = drive_id
        while True:
            page = await self._get("/files", params)
            for f in page.get("files", []):
                yield f
            if not page.get("nextPageToken"):
                return
            params["pageToken"] = page["nextPageToken"]

    # ------------------------------------------------------------------ changes

    async def _replay_changes(
        self, scope: _Scope, token: str, tokens: dict[str, str], retry: RetryState
    ) -> AsyncIterator[ConnectorEvent]:
        cursor_token: str | None = token
        while cursor_token:
            params = self._scope_params(
                scope,
                {
                    "pageToken": cursor_token,
                    "pageSize": self.opts.page_size,
                    "includeRemoved": "true",
                    "includeItemsFromAllDrives": "true",
                    "fields": f"nextPageToken,newStartPageToken,changes(changeType,removed,fileId,file({FILE_FIELDS}))",
                },
            )
            page = await self._get("/changes", params)
            for change in page.get("changes", []):
                if change.get("changeType", "file") != "file":
                    continue
                fid = change.get("fileId") or (change.get("file") or {}).get("id")
                f = change.get("file")
                if not fid:
                    continue
                if change.get("removed") or f is None or f.get("trashed"):
                    retry.succeeded(fid)
                    yield self._delete(fid)
                    continue
                for event in await self._file_events([scope], f, incremental=True, retry=retry):
                    yield event
            if page.get("nextPageToken"):
                cursor_token = page["nextPageToken"]
            else:
                cursor_token = None
                tokens[scope.key] = page.get("newStartPageToken") or token

    async def _retry_pending(self, scopes: list[_Scope], retry: RetryState) -> AsyncIterator[ConnectorEvent]:
        for fid in retry.pending():
            try:
                f = await self._get(f"/files/{fid}", {"fields": FILE_FIELDS, "supportsAllDrives": "true"})
            except SourceHTTPError as exc:
                if exc.status == 404:
                    retry.succeeded(fid)
                    yield self._delete(fid)
                else:
                    retry.failed(fid)
                continue
            except ConnectorError:
                retry.failed(fid)
                continue
            if f.get("trashed"):
                retry.succeeded(fid)
                yield self._delete(fid)
                continue
            for event in await self._file_events(scopes, f, incremental=True, retry=retry):
                yield event

    # ------------------------------------------------------------------ files

    async def _file_events(
        self, scopes: list[_Scope], f: dict[str, Any], *, incremental: bool, retry: RetryState
    ) -> list[ConnectorEvent]:
        fid = f["id"]
        mime = f.get("mimeType", "")
        if mime == FOLDER or mime == GOOGLE_APPS + "shortcut":
            return []
        try:
            export_mime = self._exports.get(mime)
            if mime.startswith(GOOGLE_APPS) and export_mime is None:
                log.debug("[%s] unsupported Google type %s for %s", self.name, mime, fid)
                return []
            in_scope = self._type_allowed(mime) and (
                not incremental or await self._in_any_scope(f, scopes)
            )
            if in_scope and not mime.startswith(GOOGLE_APPS) and int(f.get("size") or 0) > self.opts.max_bytes:
                log.info("[%s] skipping %s: larger than max_file_mb", self.name, f.get("name"))
                in_scope = False
            if not in_scope:
                retry.succeeded(fid)
                return [self._delete(fid)] if incremental else []
            if export_mime:
                content = await self._get_bytes(f"/files/{fid}/export", {"mimeType": export_mime})
            else:
                content = await self._get_bytes(f"/files/{fid}", {"alt": "media", "supportsAllDrives": "true"})
            acl = await self._file_acl(fid)
            doc = await self._document(f, content, export_mime, acl)
        except Exception as exc:  # one bad file must not abort the sync
            log.error("[%s] file %s (%s) failed: %s", self.name, fid, f.get("name"), exc)
            retry.failed(fid)
            return []
        retry.succeeded(fid)
        return [self._upsert(doc)]

    def _type_allowed(self, mime: str) -> bool:
        return self._mime_filter is None or mime in self._mime_filter

    async def _folder_info(self, folder_id: str) -> dict[str, Any]:
        if folder_id not in self._folders:
            try:
                info = await self._get(
                    f"/files/{folder_id}", {"fields": "id,name,parents", "supportsAllDrives": "true"}
                )
            except ConnectorError as exc:
                log.debug("[%s] cannot read folder %s: %s", self.name, folder_id, exc)
                info = {"id": folder_id, "name": "", "parents": []}
            self._folders[folder_id] = info
        return self._folders[folder_id]

    async def _ancestors(self, f: dict[str, Any]) -> list[dict[str, Any]]:
        """Folder chain from the file's parent up to the root (max 30 levels)."""
        chain: list[dict[str, Any]] = []
        parents = f.get("parents") or []
        while parents and len(chain) < 30:
            info = await self._folder_info(parents[0])
            chain.append(info)
            parents = info.get("parents") or []
        return chain

    async def _in_any_scope(self, f: dict[str, Any], scopes: list[_Scope]) -> bool:
        for s in scopes:
            if s.drive_id:
                if f.get("driveId") == s.drive_id:
                    return True
            elif s.folder_ids:
                if await self._in_folders(f, s):
                    return True
            else:
                return True
        return False

    async def _in_folders(self, f: dict[str, Any], scope: _Scope) -> bool:
        wanted = set(scope.folder_ids)
        if wanted & set(f.get("parents") or []):
            return True
        return any(info["id"] in wanted for info in await self._ancestors(f))

    async def _file_acl(self, fid: str) -> list[str]:
        if not self.opts.fetch_permissions:
            return []
        perms: list[dict[str, Any]] = []
        params: dict[str, Any] = {
            "fields": "nextPageToken,permissions(id,type,role,emailAddress,domain,deleted)",
            "supportsAllDrives": "true",
            "pageSize": 100,
        }
        try:
            while True:
                page = await self._get(f"/files/{fid}/permissions", params)
                perms += page.get("permissions", [])
                if not page.get("nextPageToken"):
                    break
                params["pageToken"] = page["nextPageToken"]
        except ConnectorError as exc:
            self._warn_acl_unknown(fid, str(exc))
            return []
        acl = self.map_permissions(perms)
        if not acl:
            self._warn_acl_unknown(fid, "no mappable permission")
        return acl

    def map_permissions(self, perms: list[dict[str, Any]]) -> list[str]:
        """Drive permissions -> principals (user/group by email, domain -> org-wide, anyone)."""
        out: list[str] = []
        for p in perms:
            if p.get("deleted") or p.get("role") == "none":
                continue
            kind = p.get("type")
            if kind == "user":
                out += self.acl.principals("user", p.get("emailAddress"))
            elif kind == "group":
                out += self.acl.principals("group", p.get("emailAddress"))
            elif kind == "domain":
                mapped = self.acl.lookup(f"domain:{p.get('domain', '')}")
                out += mapped if mapped is not None else [self.acl.org_wide]
            elif kind == "anyone":
                out.append(self.opts.anonymous_principal)
        return dedupe(out)

    async def _document(
        self, f: dict[str, Any], content: bytes, export_mime: str | None, acl: list[str]
    ) -> SourceDocument:
        name = f.get("name") or f["id"]
        ancestors = await self._ancestors(f)
        folder = "/".join(a.get("name", "") for a in reversed(ancestors) if a.get("name"))
        drive_id = f.get("driveId")
        owners = f.get("owners") or []
        owner = (owners[0].get("emailAddress") or owners[0].get("displayName")) if owners else None
        if export_mime:
            filename = name + EXPORT_EXTENSIONS.get(export_mime, "")
            mime = export_mime
        else:
            filename = name
            mime = f.get("mimeType") or "application/octet-stream"
        return SourceDocument(
            source_system=self.source_system,
            source_id=f["id"],
            title=name.rsplit(".", 1)[0] if not export_mime and "." in name else name,
            content=content,
            mime_type=mime,
            filename=filename,
            url=f.get("webViewLink"),
            version=str(f["version"]) if f.get("version") else None,
            source_updated_at=parse_dt(f.get("modifiedTime")),
            owner=owner,
            acl=acl,
            metadata={
                "drive_id": drive_id,
                "drive": ancestors[-1].get("name") if drive_id and ancestors else None,
                "folder": folder,
                "path": f"{folder}/{name}" if folder else name,
                "original_mime_type": f.get("mimeType"),
                "exported": bool(export_mime),
            },
        )
