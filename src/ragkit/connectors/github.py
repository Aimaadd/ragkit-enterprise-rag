"""GitHub / GitHub Enterprise connector: documentation files (git trees API), optional issues
(with comments) and discussions (GraphQL).

Files: one recursive tree call per repo; the blob SHA is the document version. The cursor keeps a
``path -> sha[:12]`` map per repo (capped by ``cursor_max_files``) so unchanged files are reported
with SEEN without downloading them. Above the cap only the root tree SHA is kept: an unchanged
tree still yields SEEN for everything, a changed one re-emits every file (the pipeline then skips
unchanged content by hash).
"""

from __future__ import annotations

import posixpath
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any, ClassVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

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
_DISCUSSIONS_QUERY = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    discussions(first: 50, after: $after, orderBy: {field: UPDATED_AT, direction: ASC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title body url createdAt updatedAt closed
        category { name }
        author { login }
        answer { body author { login } }
        comments(first: 50) { nodes { author { login } body createdAt } }
      }
    }
  }
}
"""


class GitHubOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str
    repos: list[str] = Field(min_length=1)  # "org/repo"
    base_url: str = "https://api.github.com"  # GHES: https://ghe.example.com/api/v3
    branch: str | None = None  # default: the repo's default branch
    paths: list[str] = Field(default_factory=lambda: list(DEFAULT_PATHS))
    exclude_paths: list[str] = Field(default_factory=list)
    max_file_bytes: int = 1_000_000
    include_issues: bool = False
    issues_state: str = "all"  # all | open | closed
    closed_issues_status: DocumentStatus = DocumentStatus.ACTIVE
    max_comments: int = Field(50, ge=0)
    include_wiki: bool = False  # not supported: wikis are separate git repos (ignored)
    include_discussions: bool = False
    repo_acl: dict[str, list[str]] = Field(default_factory=dict)  # "org/repo" -> principals
    public_repos_are_public: bool = False
    cursor_max_files: int = 5000  # per repo; above: only the tree SHA is kept
    rate_limit_per_sec: float | None = None
    verify_ssl: bool = True

    @field_validator("repos")
    @classmethod
    def _repos(cls, v: list[str]) -> list[str]:
        for r in v:
            if r.count("/") != 1 or not all(r.split("/")):
                raise ValueError(f"repo '{r}' must look like 'org/repo'")
        return v


@register("connector", "github")
class GitHubConnector(LocalConnector):
    """Docs, issues and discussions of GitHub repositories as documents."""

    source_system: ClassVar[str] = "github"
    emits_deletes: ClassVar[bool] = False

    def __init__(
        self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(config)
        self.opts = parse_options(GitHubOptions, config)
        self.base_url = self.opts.base_url.rstrip("/")
        self._http = HttpClient(
            self.base_url,
            headers={
                "Authorization": f"Bearer {self.opts.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            rate_limit_per_sec=self.opts.rate_limit_per_sec,
            verify=self.opts.verify_ssl,
            transport=transport,
        )
        self._globs = GlobFilter(self.opts.paths, self.opts.exclude_paths)
        if self.opts.include_wiki:
            log.warning("github %s: include_wiki is not supported and is ignored", self.name)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def healthcheck(self) -> bool:
        try:
            return (await self._http.get("/rate_limit")).is_success
        except ConnectorError:
            return False

    @property
    def _graphql_url(self) -> str:
        if self.base_url.endswith("/api/v3"):
            return self.base_url[: -len("/v3")] + "/graphql"
        return f"{self.base_url}/graphql"

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        state = (decode_json_cursor(cursor).get("repos") or {}) if cursor else {}
        next_state: dict[str, Any] = {}
        for repo in self.opts.repos:
            prev = state.get(repo) or {}
            new: dict[str, Any] = {}
            meta = await self._http.get_json(f"/repos/{repo}")
            ctx = _Repo(repo, meta, self.opts.branch or meta.get("default_branch") or "main")
            ctx.acl = self._repo_acl(ctx)
            if prev.get("branch") != ctx.branch:
                prev = {}  # branch changed: nothing is comparable
            async for ev in self._sync_files(ctx, prev, new):
                yield ev
            if self.opts.include_issues:
                async for ev in self._sync_issues(ctx, prev, new):
                    yield ev
            if self.opts.include_discussions:
                async for ev in self._sync_discussions(ctx, prev, new):
                    yield ev
            new["branch"] = ctx.branch
            next_state[repo] = new
        self._next_cursor = encode_json_cursor({"repos": next_state})

    def _repo_acl(self, ctx: _Repo) -> list[str]:
        """repo_acl mapping > public (only if opted in) > ``org/repo`` principal for private repos."""
        if ctx.repo in self.opts.repo_acl:
            return list(self.opts.repo_acl[ctx.repo])
        if not ctx.private:
            return [PUBLIC_PRINCIPAL] if self.opts.public_repos_are_public else list(self.config.default_acl)
        return [f"github:{ctx.repo}"]  # restricted: granted only through repo_acl / ACL sync

    # ------------------------------------------------------------------ files

    async def _sync_files(
        self, ctx: _Repo, prev: dict[str, Any], new: dict[str, Any]
    ) -> AsyncIterator[ConnectorEvent]:
        tree = await self._http.get_json(
            f"/repos/{ctx.repo}/git/trees/{ctx.branch}", params={"recursive": "1"}
        )
        if tree.get("truncated"):
            log.warning("github %s: tree of %s is truncated by the API", self.name, ctx.repo)
        tree_sha = str(tree.get("sha") or "")
        prev_files: dict[str, str] | None = prev.get("files")
        same_tree = bool(tree_sha) and tree_sha == prev.get("tree")
        files: dict[str, str] = {}
        failed = False
        for entry in tree.get("tree") or []:
            path, sha = str(entry.get("path")), str(entry.get("sha"))
            if entry.get("type") != "blob" or entry.get("mode") == "120000":
                continue
            if not self._globs.matches(path):
                continue
            source_id = f"{ctx.repo}:{path}"
            if int(entry.get("size") or 0) > self.opts.max_file_bytes:
                log.info("github %s: %s too large, skipped", self.name, source_id)
                continue
            known = prev_files.get(path) if prev_files is not None else None
            if (prev_files is None and same_tree) or known == sha[:_SHA_LEN]:
                files[path] = sha[:_SHA_LEN]
                yield self._seen(source_id)
                continue
            try:
                doc = await self._file_document(ctx, path, sha)
            except Exception as exc:
                log.error("github %s: skipping %s: %s", self.name, source_id, exc)
                failed = True
                if known:
                    files[path] = known  # retry next time
                yield self._seen(source_id)
            else:
                files[path] = sha[:_SHA_LEN]
                yield self._upsert(doc)
        new["tree"] = None if failed else tree_sha
        new["files"] = files if len(files) <= self.opts.cursor_max_files else None

    async def _file_document(self, ctx: _Repo, path: str, sha: str) -> SourceDocument:
        resp = await self._http.get(
            f"/repos/{ctx.repo}/git/blobs/{sha}", headers={"Accept": "application/vnd.github.raw+json"}
        )
        raise_for_status(resp)
        content = resp.content
        ext = posixpath.splitext(path.lower())[1]
        mime = _TEXT_MIME.get(ext) or guess_mime(path, "text/plain")
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{ctx.repo}:{path}",
            title=f"{derive_title(path, content, mime)}",
            content=content,
            mime_type=mime,
            filename=posixpath.basename(path),
            url=f"{ctx.html_url}/blob/{ctx.branch}/{path}",
            version=sha,
            owner=ctx.repo.split("/")[0],
            acl=list(ctx.acl),
            metadata=self._merge_metadata(ctx.metadata(kind="file", path=path)),
        )

    # ------------------------------------------------------------------ issues

    async def _paginate(self, url: str, params: dict[str, Any] | None = None) -> AsyncIterator[Any]:
        next_url: str | None = url
        while next_url:
            resp = await self._http.get(next_url, params=params if next_url == url else None)
            raise_for_status(resp)
            body = resp.json()
            for item in body if isinstance(body, list) else []:
                yield item
            next_url = (resp.links.get("next") or {}).get("url")

    async def _sync_issues(
        self, ctx: _Repo, prev: dict[str, Any], new: dict[str, Any]
    ) -> AsyncIterator[ConnectorEvent]:
        since = parse_datetime(prev.get("issues_since"))
        max_seen, floor = since, None
        params = {
            "state": self.opts.issues_state,
            "per_page": 100,
            "sort": "updated",
            "direction": "asc",
        }
        async for item in self._paginate(f"/repos/{ctx.repo}/issues", params):
            if "pull_request" in item:
                continue
            source_id = f"{ctx.repo}:issue:{item['number']}"
            updated = parse_datetime(item.get("updated_at"))
            if since and updated and updated <= since:
                yield self._seen(source_id)
                continue
            try:
                comments = await self._issue_comments(item)
                event = self._upsert(self._issue_document(ctx, item, comments))
            except Exception as exc:
                log.error("github %s: skipping %s: %s", self.name, source_id, exc)
                event = self._seen(source_id)
                if updated and (floor is None or updated < floor):
                    floor = updated
            else:
                if updated and (max_seen is None or updated > max_seen):
                    max_seen = updated
            yield event
        new["issues_since"] = _cursor_time(max_seen, floor)

    async def _issue_comments(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        if not item.get("comments") or not self.opts.max_comments:
            return []
        comments = [c async for c in self._paginate(str(item["comments_url"]), {"per_page": 100})]
        return comments[-self.opts.max_comments :]

    def _issue_document(
        self, ctx: _Repo, item: dict[str, Any], comments: list[dict[str, Any]]
    ) -> SourceDocument:
        number, title = item["number"], str(item.get("title") or "")
        state = str(item.get("state") or "")
        labels = [str(lb.get("name")) for lb in item.get("labels") or [] if isinstance(lb, dict)]
        assignees = [a.get("login") for a in item.get("assignees") or []]
        author = (item.get("user") or {}).get("login")
        md = MarkdownDoc(f"{ctx.repo}#{number} {title}").table(
            [
                ("Dépôt", ctx.repo),
                ("État", state),
                ("Motif de clôture", item.get("state_reason")),
                ("Étiquettes", labels),
                ("Assignés", assignees),
                ("Auteur", author),
                ("Jalon", (item.get("milestone") or {}).get("title")),
                ("Créé", item.get("created_at")),
                ("Mis à jour", item.get("updated_at")),
                ("Fermé", item.get("closed_at")),
            ]
        )
        md.section("Description", shift_headings(item.get("body") or "", 2))
        parts = [
            f"### {(c.get('user') or {}).get('login', 'inconnu')} — {str(c.get('created_at'))[:10]}"
            f"\n\n{shift_headings(c.get('body') or '', 3).strip()}"
            for c in comments
            if (c.get("body") or "").strip()
        ]
        md.section("Commentaires", "\n\n".join(parts))
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{ctx.repo}:issue:{number}",
            title=f"{ctx.repo}#{number} {title}",
            content=md.encode(),
            mime_type="text/markdown",
            filename=f"{ctx.repo.replace('/', '-')}-{number}.md",
            url=item.get("html_url"),
            version=str(item.get("updated_at")),
            status=self.opts.closed_issues_status if state == "closed" else DocumentStatus.ACTIVE,
            owner=author,
            acl=list(ctx.acl),
            source_updated_at=parse_datetime(item.get("updated_at")),
            metadata=self._merge_metadata(
                ctx.metadata(
                    kind="issue",
                    number=number,
                    state=state,
                    state_reason=item.get("state_reason"),
                    labels=labels,
                    assignees=assignees,
                    author=author,
                )
            ),
        )

    # ------------------------------------------------------------------ discussions

    async def _sync_discussions(
        self, ctx: _Repo, prev: dict[str, Any], new: dict[str, Any]
    ) -> AsyncIterator[ConnectorEvent]:
        since = parse_datetime(prev.get("discussions_since"))
        max_seen, floor = since, None
        owner, name = ctx.repo.split("/")
        after: str | None = None
        while True:
            resp = await self._http.post(
                self._graphql_url,
                json={
                    "query": _DISCUSSIONS_QUERY,
                    "variables": {"owner": owner, "name": name, "after": after},
                },
            )
            raise_for_status(resp)
            body = resp.json()
            if body.get("errors") and not body.get("data"):
                raise ConnectorError(f"GitHub GraphQL error for {ctx.repo}: {body['errors']}")
            page = (((body.get("data") or {}).get("repository") or {}).get("discussions")) or {}
            for node in page.get("nodes") or []:
                source_id = f"{ctx.repo}:discussion:{node.get('number')}"
                updated = parse_datetime(node.get("updatedAt"))
                if since and updated and updated <= since:
                    yield self._seen(source_id)
                    continue
                try:
                    event = self._upsert(self._discussion_document(ctx, node))
                except Exception as exc:
                    log.error("github %s: skipping %s: %s", self.name, source_id, exc)
                    event = self._seen(source_id)
                    if updated and (floor is None or updated < floor):
                        floor = updated
                else:
                    if updated and (max_seen is None or updated > max_seen):
                        max_seen = updated
                yield event
            info = page.get("pageInfo") or {}
            if not info.get("hasNextPage"):
                break
            after = info.get("endCursor")
        new["discussions_since"] = _cursor_time(max_seen, floor)

    def _discussion_document(self, ctx: _Repo, node: dict[str, Any]) -> SourceDocument:
        number, title = node["number"], str(node.get("title") or "")
        author = (node.get("author") or {}).get("login")
        category = (node.get("category") or {}).get("name")
        md = MarkdownDoc(f"{ctx.repo} discussion #{number} {title}").table(
            [
                ("Dépôt", ctx.repo),
                ("Catégorie", category),
                ("Auteur", author),
                ("Clôturée", "oui" if node.get("closed") else None),
                ("Créé", node.get("createdAt")),
                ("Mis à jour", node.get("updatedAt")),
            ]
        )
        md.section("Discussion", shift_headings(node.get("body") or "", 2))
        answer = node.get("answer")
        if answer:
            md.section("Réponse acceptée", shift_headings(answer.get("body") or "", 2))
        comments = ((node.get("comments") or {}).get("nodes")) or []
        md.section(
            "Commentaires",
            "\n\n".join(
                f"### {(c.get('author') or {}).get('login', 'inconnu')} — {str(c.get('createdAt'))[:10]}"
                f"\n\n{shift_headings(c.get('body') or '', 3).strip()}"
                for c in comments
                if (c.get("body") or "").strip()
            ),
        )
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{ctx.repo}:discussion:{number}",
            title=f"{ctx.repo} discussion #{number} {title}",
            content=md.encode(),
            mime_type="text/markdown",
            filename=f"{ctx.repo.replace('/', '-')}-discussion-{number}.md",
            url=node.get("url"),
            version=str(node.get("updatedAt")),
            owner=author,
            acl=list(ctx.acl),
            source_updated_at=parse_datetime(node.get("updatedAt")),
            metadata=self._merge_metadata(
                ctx.metadata(kind="discussion", number=number, category=category, author=author)
            ),
        )


class _Repo:
    """Per-sync repository context (API metadata + resolved branch and ACL)."""

    def __init__(self, repo: str, meta: dict[str, Any], branch: str):
        self.repo = repo
        self.branch = branch
        self.html_url = str(meta.get("html_url") or f"https://github.com/{repo}").rstrip("/")
        self.visibility = str(meta.get("visibility") or ("private" if meta.get("private") else "public"))
        self.private = bool(meta.get("private")) or self.visibility in ("private", "internal")
        self.archived = bool(meta.get("archived"))
        self.acl: list[str] = []

    def metadata(self, **extra: Any) -> dict[str, Any]:
        data = {
            "repo": self.repo,
            "branch": self.branch,
            "visibility": self.visibility,
            "archived": self.archived or None,
            **extra,
        }
        return {k: v for k, v in data.items() if v not in (None, "", [])}


def _cursor_time(max_seen: datetime | None, floor: datetime | None) -> str | None:
    """Next ``since``: latest processed update, never past an item that failed."""
    value = max_seen
    if floor and (value is None or floor < value):
        value = floor
    return value.isoformat() if value else None
