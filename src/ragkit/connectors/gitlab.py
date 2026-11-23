"""GitLab (SaaS or self-managed) connector: documentation files from the repository tree, optional
issues with notes.

Same model as the GitHub connector: blob SHA = version, cursor keeps a capped ``path -> sha[:12]``
map per project so unchanged files are SEEN without being downloaded.
"""

from __future__ import annotations

import posixpath
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any, ClassVar
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ragkit.connectors._common import (
    GlobFilter,
    LocalConnector,
    decode_json_cursor,
    derive_title,
    encode_json_cursor,
    guess_mime,
    parse_options,
)
from ragkit.connectors._http import HttpClient, raise_for_status
from ragkit.connectors._markdown import MarkdownDoc, parse_datetime, shift_headings
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import PUBLIC_PRINCIPAL, ConnectorEvent, DocumentStatus, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

DEFAULT_PATHS = ["**/*.md", "**/*.mdx", "**/*.rst", "docs/**"]
_SHA_LEN = 12
_TEXT_MIME = {
    ".md": "text/markdown",
    ".mdx": "text/markdown",
    ".markdown": "text/markdown",
    ".rst": "text/x-rst",
    ".adoc": "text/plain",
}


class GitLabOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str  # personal / project / group access token
    auth: str = "private-token"  # private-token (PRIVATE-TOKEN header) | bearer (OAuth)
    base_url: str = "https://gitlab.com"  # self-managed: https://gitlab.example.com
    projects: list[str | int] = Field(min_length=1)  # numeric ids or "group/project" paths
    ref: str | None = None  # branch/tag; default: the project's default branch
    paths: list[str] = Field(default_factory=lambda: list(DEFAULT_PATHS))
    exclude_paths: list[str] = Field(default_factory=list)
    max_file_bytes: int = 1_000_000
    include_issues: bool = False
    issues_state: str = "all"  # all | opened | closed
    closed_issues_status: DocumentStatus = DocumentStatus.ACTIVE
    include_confidential_issues: bool = False
    confidential_acl: dict[str, list[str]] = Field(default_factory=dict)  # project -> principals
    max_comments: int = Field(50, ge=0)
    project_acl: dict[str, list[str]] = Field(default_factory=dict)  # path or id -> principals
    public_projects_are_public: bool = False
    cursor_max_files: int = 5000
    rate_limit_per_sec: float | None = None
    verify_ssl: bool = True


@register("connector", "gitlab")
class GitLabConnector(LocalConnector):
    """Docs and issues of GitLab projects as documents."""

    source_system: ClassVar[str] = "gitlab"
    emits_deletes: ClassVar[bool] = False

    def __init__(
        self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(config)
        self.opts = parse_options(GitLabOptions, config)
        if self.opts.auth not in ("private-token", "bearer"):
            raise ConnectorError(f"Connector '{config.name}': auth must be private-token or bearer")
        headers = (
            {"Authorization": f"Bearer {self.opts.token}"}
            if self.opts.auth == "bearer"
            else {"PRIVATE-TOKEN": self.opts.token}
        )
        self._http = HttpClient(
            f"{self.opts.base_url.rstrip('/')}/api/v4",
            headers=headers,
            rate_limit_per_sec=self.opts.rate_limit_per_sec,
            verify=self.opts.verify_ssl,
            transport=transport,
        )
        self._globs = GlobFilter(self.opts.paths, self.opts.exclude_paths)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def healthcheck(self) -> bool:
        try:
            return (await self._http.get("/version")).is_success
        except ConnectorError:
            return False

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        state = (decode_json_cursor(cursor).get("projects") or {}) if cursor else {}
        next_state: dict[str, Any] = {}
        for ref in self.opts.projects:
            meta = await self._http.get_json(f"/projects/{quote(str(ref), safe='')}")
            ctx = _Project(meta, self.opts.ref)
            ctx.acl = self._project_acl(ctx)
            prev = state.get(ctx.path) or {}
            if prev.get("ref") != ctx.ref:
                prev = {}
            new: dict[str, Any] = {"ref": ctx.ref}
            async for ev in self._sync_files(ctx, prev, new):
                yield ev
            if self.opts.include_issues:
                async for ev in self._sync_issues(ctx, prev, new):
                    yield ev
            next_state[ctx.path] = new
        self._next_cursor = encode_json_cursor({"projects": next_state})

    def _project_acl(self, ctx: _Project) -> list[str]:
        for key in (ctx.path, str(ctx.id)):
            if key in self.opts.project_acl:
                return list(self.opts.project_acl[key])
        if ctx.visibility == "public":
            return [PUBLIC_PRINCIPAL] if self.opts.public_projects_are_public else list(self.config.default_acl)
        return [f"gitlab:{ctx.path}"]  # private/internal: granted only through project_acl

    async def _paginate(self, path: str, params: dict[str, Any] | None = None) -> AsyncIterator[Any]:
        params = dict(params or {})
        params.setdefault("per_page", 100)
        url: str | None = path
        page = 1
        while url:
            resp = await self._http.get(url, params=params if url == path else None)
            raise_for_status(resp)
            body = resp.json()
            for item in body if isinstance(body, list) else []:
                yield item
            link = (resp.links.get("next") or {}).get("url")
            if link:
                url = link
            elif resp.headers.get("x-next-page"):
                page = int(resp.headers["x-next-page"])
                url, params = path, {**params, "page": page}
            else:
                url = None

    # ------------------------------------------------------------------ files

    async def _sync_files(
        self, ctx: _Project, prev: dict[str, Any], new: dict[str, Any]
    ) -> AsyncIterator[ConnectorEvent]:
        head = (
            await self._http.get_json(
                f"/projects/{ctx.id}/repository/commits/{quote(ctx.ref, safe='')}"
            )
        ).get("id")
        prev_files: dict[str, str] | None = prev.get("files")
        same_head = bool(head) and head == prev.get("head")
        files: dict[str, str] = {}
        failed = False
        entries = self._paginate(
            f"/projects/{ctx.id}/repository/tree", {"recursive": "true", "ref": ctx.ref}
        )
        async for entry in entries:
            path, sha = str(entry.get("path")), str(entry.get("id"))
            if entry.get("type") != "blob" or not self._globs.matches(path):
                continue
            source_id = f"{ctx.path}:{path}"
            known = prev_files.get(path) if prev_files is not None else None
            if (prev_files is None and same_head) or known == sha[:_SHA_LEN]:
                files[path] = sha[:_SHA_LEN]
                yield self._seen(source_id)
                continue
            try:
                doc = await self._file_document(ctx, path, sha)
            except Exception as exc:
                log.error("gitlab %s: skipping %s: %s", self.name, source_id, exc)
                failed = True
                if known:
                    files[path] = known
                yield self._seen(source_id)
            else:
                if doc is None:
                    yield self._seen(source_id)  # too large: not indexed, nothing to delete
                    continue
                files[path] = sha[:_SHA_LEN]
                yield self._upsert(doc)
        new["head"] = None if failed else head
        new["files"] = files if len(files) <= self.opts.cursor_max_files else None

    async def _file_document(self, ctx: _Project, path: str, sha: str) -> SourceDocument | None:
        resp = await self._http.get(f"/projects/{ctx.id}/repository/blobs/{sha}/raw")
        raise_for_status(resp)
        content = resp.content
        if len(content) > self.opts.max_file_bytes:
            log.info("gitlab %s: %s:%s too large, skipped", self.name, ctx.path, path)
            return None
        mime = _TEXT_MIME.get(posixpath.splitext(path.lower())[1]) or guess_mime(path, "text/plain")
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{ctx.path}:{path}",
            title=derive_title(path, content, mime),
            content=content,
            mime_type=mime,
            filename=posixpath.basename(path),
            url=f"{ctx.web_url}/-/blob/{ctx.ref}/{quote(path)}",
            version=sha,
            owner=ctx.path.split("/")[0],
            acl=list(ctx.acl),
            metadata=self._merge_metadata(ctx.metadata(kind="file", path=path)),
        )

    # ------------------------------------------------------------------ issues

    async def _sync_issues(
        self, ctx: _Project, prev: dict[str, Any], new: dict[str, Any]
    ) -> AsyncIterator[ConnectorEvent]:
        since = parse_datetime(prev.get("issues_since"))
        max_seen, floor = since, None
        params: dict[str, Any] = {"scope": "all", "order_by": "updated_at", "sort": "asc"}
        if self.opts.issues_state != "all":
            params["state"] = self.opts.issues_state
        async for item in self._paginate(f"/projects/{ctx.id}/issues", params):
            if item.get("confidential") and not self.opts.include_confidential_issues:
                continue  # never index confidential issues unless explicitly enabled
            source_id = f"{ctx.path}:issue:{item['iid']}"
            updated = parse_datetime(item.get("updated_at"))
            if since and updated and updated <= since:
                yield self._seen(source_id)
                continue
            try:
                notes = await self._notes(ctx, item)
                event = self._upsert(self._issue_document(ctx, item, notes))
            except Exception as exc:
                log.error("gitlab %s: skipping %s: %s", self.name, source_id, exc)
                event = self._seen(source_id)
                if updated and (floor is None or updated < floor):
                    floor = updated
            else:
                if updated and (max_seen is None or updated > max_seen):
                    max_seen = updated
            yield event
        new["issues_since"] = _cursor_time(max_seen, floor)

    async def _notes(self, ctx: _Project, item: dict[str, Any]) -> list[dict[str, Any]]:
        if not item.get("user_notes_count") or not self.opts.max_comments:
            return []
        notes = [
            n
            async for n in self._paginate(
                f"/projects/{ctx.id}/issues/{item['iid']}/notes",
                {"order_by": "created_at", "sort": "asc"},
            )
            if not n.get("system") and not n.get("internal")
        ]
        return notes[-self.opts.max_comments :]

    def _issue_document(
        self, ctx: _Project, item: dict[str, Any], notes: list[dict[str, Any]]
    ) -> SourceDocument:
        iid, title = item["iid"], str(item.get("title") or "")
        state = str(item.get("state") or "")
        labels = [str(lb) for lb in item.get("labels") or []]
        assignees = [a.get("name") or a.get("username") for a in item.get("assignees") or []]
        author = (item.get("author") or {}).get("name") or (item.get("author") or {}).get("username")
        confidential = bool(item.get("confidential"))
        md = MarkdownDoc(f"{ctx.path}#{iid} {title}").table(
            [
                ("Projet", ctx.path),
                ("État", state),
                ("Étiquettes", labels),
                ("Assignés", assignees),
                ("Auteur", author),
                ("Jalon", (item.get("milestone") or {}).get("title")),
                ("Confidentiel", "oui" if confidential else None),
                ("Créé", item.get("created_at")),
                ("Mis à jour", item.get("updated_at")),
                ("Fermé", item.get("closed_at")),
            ]
        )
        md.section("Description", shift_headings(item.get("description") or "", 2))
        md.section(
            "Commentaires",
            "\n\n".join(
                f"### {(n.get('author') or {}).get('name', 'inconnu')} — {str(n.get('created_at'))[:10]}"
                f"\n\n{shift_headings(n.get('body') or '', 3).strip()}"
                for n in notes
                if (n.get("body") or "").strip()
            ),
        )
        acl = (
            list(self.opts.confidential_acl.get(ctx.path) or [f"gitlab-confidential:{ctx.path}"])
            if confidential
            else list(ctx.acl)
        )
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{ctx.path}:issue:{iid}",
            title=f"{ctx.path}#{iid} {title}",
            content=md.encode(),
            mime_type="text/markdown",
            filename=f"{ctx.path.replace('/', '-')}-{iid}.md",
            url=item.get("web_url"),
            version=str(item.get("updated_at")),
            status=self.opts.closed_issues_status if state == "closed" else DocumentStatus.ACTIVE,
            owner=author,
            acl=acl,
            source_updated_at=parse_datetime(item.get("updated_at")),
            metadata=self._merge_metadata(
                ctx.metadata(
                    kind="issue",
                    iid=iid,
                    state=state,
                    labels=labels,
                    assignees=assignees,
                    author=author,
                    confidential=confidential or None,
                )
            ),
        )


class _Project:
    """Per-sync project context."""

    def __init__(self, meta: dict[str, Any], ref: str | None):
        self.id = meta["id"]
        self.path = str(meta.get("path_with_namespace") or meta["id"])
        self.web_url = str(meta.get("web_url") or "").rstrip("/")
        self.visibility = str(meta.get("visibility") or "private")
        self.archived = bool(meta.get("archived"))
        self.ref = ref or str(meta.get("default_branch") or "main")
        self.acl: list[str] = []

    def metadata(self, **extra: Any) -> dict[str, Any]:
        data = {
            "project": self.path,
            "ref": self.ref,
            "visibility": self.visibility,
            "archived": self.archived or None,
            **extra,
        }
        return {k: v for k, v in data.items() if v not in (None, "", [])}


def _cursor_time(max_seen: datetime | None, floor: datetime | None) -> str | None:
    value = max_seen
    if floor and (value is None or floor < value):
        value = floor
    return value.isoformat() if value else None
