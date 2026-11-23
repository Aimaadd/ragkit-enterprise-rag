"""Jira connector (Cloud: email + API token, Data Center: personal access token).

Each issue becomes one markdown document (``# KEY Summary``, metadata table, ``## Description``,
``## Commentaires``). Incremental sync uses ``updated >= "yyyy/MM/dd HH:mm"``; unchanged issues are
reported with SEEN from a cheap ``fields=updated`` listing so the pipeline can reconcile deletions.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ragkit.connectors._common import (
    LocalConnector,
    decode_json_cursor,
    encode_json_cursor,
    parse_options,
)
from ragkit.connectors._http import HttpClient, raise_for_status
from ragkit.connectors._markdown import (
    MarkdownDoc,
    adf_to_markdown,
    parse_datetime,
    wiki_to_markdown,
)
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, DocumentStatus, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

BASE_FIELDS = [
    "summary",
    "description",
    "status",
    "resolution",
    "priority",
    "issuetype",
    "project",
    "assignee",
    "reporter",
    "labels",
    "components",
    "fixVersions",
    "created",
    "updated",
    "security",
    "parent",
]
_ORDER_BY_RE = re.compile(r"\s+order\s+by\s+.*$", re.I | re.S)


class JiraOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    deployment: str = "auto"  # auto | cloud | datacenter
    email: str | None = None  # Cloud (and DC basic auth)
    api_token: str | None = None
    pat: str | None = None  # Data Center personal access token (Bearer)
    projects: list[str] = Field(default_factory=list)
    jql: str | None = None  # overrides the default ``project in (...)``
    include_comments: bool = True
    max_comments: int = Field(50, ge=0)  # most recent N
    include_restricted_comments: bool = False  # comments with visibility / internal notes
    fields: list[str] | dict[str, str] = Field(default_factory=list)  # extra id [-> label]
    include_attachments: bool = False
    max_attachment_bytes: int = 20_000_000
    security_level_acl: dict[str, list[str]] = Field(default_factory=dict)  # level id|name
    project_acl: dict[str, list[str]] = Field(default_factory=dict)  # project key
    status_map: dict[str, DocumentStatus] = Field(default_factory=dict)  # status name -> status
    obsolete_resolutions: list[str] = Field(
        default_factory=lambda: ["Duplicate", "Won't Do", "Won't Fix", "Cannot Reproduce", "Rejected"]
    )
    timezone: str = "UTC"  # tz of the API user's profile (JQL dates are interpreted in it)
    lookback_minutes: int = Field(5, ge=0)
    page_size: int = Field(100, ge=1, le=100)
    rate_limit_per_sec: float | None = None
    verify_ssl: bool = True

    @field_validator("deployment")
    @classmethod
    def _deployment(cls, v: str) -> str:
        if v not in ("auto", "cloud", "datacenter"):
            raise ValueError("must be auto, cloud or datacenter")
        return v

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone '{v}'") from exc
        return v

    @model_validator(mode="after")
    def _scope(self) -> JiraOptions:
        if not self.jql and not self.projects:
            raise ValueError("set `projects` or `jql`")
        return self


@register("connector", "jira")
class JiraConnector(LocalConnector):
    """Jira issues (+ comments, optional attachments) as markdown documents."""

    source_system: ClassVar[str] = "jira"
    emits_deletes: ClassVar[bool] = False

    def __init__(self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__(config)
        self.opts = parse_options(JiraOptions, config)
        self.base_url = self.opts.base_url.rstrip("/")
        host = httpx.URL(self.base_url).host
        self.cloud = self.opts.deployment == "cloud" or (
            self.opts.deployment == "auto" and host.endswith(".atlassian.net")
        )
        self.api = "3" if self.cloud else "2"
        headers: dict[str, str] = {"Accept": "application/json"}
        auth: tuple[str, str] | None = None
        if self.opts.pat:
            headers["Authorization"] = f"Bearer {self.opts.pat}"
        elif self.opts.email and self.opts.api_token:
            auth = (self.opts.email, self.opts.api_token)
        else:
            raise ConnectorError(
                f"Connector '{config.name}': set `pat` (Data Center) or `email` + `api_token` (Cloud)"
            )
        self._http = HttpClient(
            f"{self.base_url}/rest/api/{self.api}",
            headers=headers,
            auth=auth,
            rate_limit_per_sec=self.opts.rate_limit_per_sec,
            verify=self.opts.verify_ssl,
            transport=transport,
        )
        self._tz = ZoneInfo(self.opts.timezone)
        self._extra_fields = (
            dict(self.opts.fields)
            if isinstance(self.opts.fields, dict)
            else {f: f for f in self.opts.fields}
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def healthcheck(self) -> bool:
        try:
            return (await self._http.get("/myself")).is_success
        except ConnectorError:
            return False

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        started = datetime.now(UTC)
        since = parse_datetime(decode_json_cursor(cursor).get("since"))
        max_seen: datetime | None = since
        failed_floor: datetime | None = None
        handled: set[str] = set()

        jql = self._jql(since)
        async for issue in self._search(jql, self._request_fields()):
            key = str(issue.get("key"))
            updated = parse_datetime((issue.get("fields") or {}).get("updated"))
            handled.add(key)
            try:
                events = await self._issue_events(issue)
            except Exception as exc:
                log.error("jira %s: skipping issue %s: %s", self.name, key, exc)
                events = [self._seen(key)]  # keep the known version, never delete on a failure
                if updated and (failed_floor is None or updated < failed_floor):
                    failed_floor = updated
            else:
                if updated and (max_seen is None or updated > max_seen):
                    max_seen = updated
            for ev in events:
                yield ev

        if since is not None:  # reconciliation: ids of everything still in scope
            listing_fields = ["updated"] + (["attachment"] if self.opts.include_attachments else [])
            async for item in self._search(self._jql(None), listing_fields):
                key = str(item.get("key"))
                if key in handled:
                    continue
                yield self._seen(key)
                for att in (item.get("fields") or {}).get("attachment") or []:
                    yield self._seen(f"{key}#attachment-{att.get('id')}")

        next_since = max_seen or started
        if failed_floor and failed_floor < next_since:
            next_since = failed_floor
        self._next_cursor = encode_json_cursor({"since": next_since.isoformat()})

    # ------------------------------------------------------------------ search

    def _jql(self, since: datetime | None) -> str:
        if self.opts.jql:
            base = _ORDER_BY_RE.sub("", self.opts.jql).strip()
        else:
            base = "project in (" + ",".join(f'"{p}"' for p in self.opts.projects) + ")"
        if since is None:
            return f"{base} ORDER BY updated ASC"
        floor = (since - timedelta(minutes=self.opts.lookback_minutes)).astimezone(self._tz)
        return f'({base}) AND updated >= "{floor:%Y/%m/%d %H:%M}" ORDER BY updated ASC'

    def _request_fields(self) -> list[str]:
        fields = list(BASE_FIELDS)
        if self.opts.include_comments:
            fields.append("comment")
        if self.opts.include_attachments:
            fields.append("attachment")
        return [*fields, *self._extra_fields]

    async def _search(self, jql: str, fields: list[str]) -> AsyncIterator[dict[str, Any]]:
        size = self.opts.page_size
        if self.cloud:  # /search/jql: token pagination
            token: str | None = None
            while True:
                params: dict[str, Any] = {"jql": jql, "fields": ",".join(fields), "maxResults": size}
                if token:
                    params["nextPageToken"] = token
                data = await self._http.get_json("/search/jql", params=params)
                for issue in data.get("issues") or []:
                    yield issue
                token = data.get("nextPageToken")
                if not token or data.get("isLast"):
                    return
        else:
            start = 0
            while True:
                data = await self._http.get_json(
                    "/search",
                    params={"jql": jql, "fields": ",".join(fields), "startAt": start, "maxResults": size},
                )
                issues = data.get("issues") or []
                for issue in issues:
                    yield issue
                start += len(issues)
                if not issues or start >= int(data.get("total", 0)):
                    return

    # ------------------------------------------------------------------ documents

    async def _issue_events(self, issue: dict[str, Any]) -> list[ConnectorEvent]:
        key = str(issue["key"])
        f = issue.get("fields") or {}
        comments = await self._comments(key, f) if self.opts.include_comments else []
        doc = self._document(key, f, comments)
        events = [self._upsert(doc)]
        if self.opts.include_attachments:
            for att in f.get("attachment") or []:
                events.append(await self._attachment_event(key, f, att, doc))
        return events

    async def _comments(self, key: str, f: dict[str, Any]) -> list[dict[str, Any]]:
        limit = self.opts.max_comments
        if limit == 0:
            return []
        block = f.get("comment")
        comments = list((block or {}).get("comments") or [])
        total = int((block or {}).get("total", len(comments)))
        if block is None or total > len(comments):
            try:
                comments = await self._fetch_comments(key, total if block else 0)
            except ConnectorError as exc:
                log.warning("jira %s: comments of %s unavailable: %s", self.name, key, exc)
        if not self.opts.include_restricted_comments:
            comments = [c for c in comments if not c.get("visibility") and c.get("jsdPublic", True)]
        return comments[-limit:]

    async def _fetch_comments(self, key: str, total_hint: int) -> list[dict[str, Any]]:
        n = self.opts.max_comments
        start = max(0, total_hint - n)
        data = await self._http.get_json(
            f"/issue/{key}/comment", params={"startAt": start, "maxResults": n, "orderBy": "created"}
        )
        total = int(data.get("total", 0))
        if start == 0 and total > n:
            data = await self._http.get_json(
                f"/issue/{key}/comment",
                params={"startAt": total - n, "maxResults": n, "orderBy": "created"},
            )
        return list(data.get("comments") or [])

    def _document(self, key: str, f: dict[str, Any], comments: list[dict[str, Any]]) -> SourceDocument:
        summary = str(f.get("summary") or key)
        status_name = _name(f.get("status"))
        resolution = _name(f.get("resolution"))
        project = f.get("project") or {}
        security = f.get("security") or None
        assignee, reporter = f.get("assignee") or {}, f.get("reporter") or {}
        labels = list(f.get("labels") or [])
        components = [_name(c) for c in f.get("components") or []]
        versions = [_name(v) for v in f.get("fixVersions") or []]
        created, updated = parse_datetime(f.get("created")), parse_datetime(f.get("updated"))

        rows: list[tuple[str, Any]] = [
            ("Type", _name(f.get("issuetype"))),
            ("Statut", status_name),
            ("Résolution", resolution),
            ("Priorité", _name(f.get("priority"))),
            ("Projet", _name(project) or project.get("key")),
            ("Assigné à", assignee.get("displayName")),
            ("Rapporteur", reporter.get("displayName")),
            ("Étiquettes", labels),
            ("Composants", components),
            ("Versions corrigées", versions),
            ("Niveau de sécurité", _name(security)),
            ("Parent", (f.get("parent") or {}).get("key")),
            ("Créé", created.isoformat() if created else None),
            ("Mis à jour", updated.isoformat() if updated else None),
        ]
        rows += [(label, _value(f.get(fid))) for fid, label in self._extra_fields.items()]

        md = MarkdownDoc(f"{key} {summary}").table(rows)
        md.section("Description", _text(f.get("description"), 2))
        md.section("Commentaires", self._render_comments(comments))

        project_key = project.get("key") or key.split("-")[0]
        metadata = self._merge_metadata(
            {
                "key": key,
                "project": project_key,
                "issue_type": _name(f.get("issuetype")),
                "status": status_name,
                "status_category": ((f.get("status") or {}).get("statusCategory") or {}).get("key"),
                "resolution": resolution,
                "priority": _name(f.get("priority")),
                "labels": labels,
                "components": components,
                "fix_versions": versions,
                "security_level": _name(security),
                "parent": (f.get("parent") or {}).get("key"),
                "comment_count": len(comments),
            }
        )
        metadata = {k: v for k, v in metadata.items() if v not in (None, "", [])}
        return SourceDocument(
            source_system=self.source_system,
            source_id=key,
            title=f"{key} {summary}",
            content=md.encode(),
            mime_type="text/markdown",
            filename=f"{key}.md",
            url=f"{self.base_url}/browse/{key}",
            version=str(f.get("updated") or ""),
            status=self._status(status_name, resolution),
            owner=assignee.get("displayName") or reporter.get("displayName"),
            acl=self._acl(project_key, security),
            source_updated_at=updated,
            metadata=metadata,
        )

    def _render_comments(self, comments: list[dict[str, Any]]) -> str:
        parts = []
        for c in comments:
            author = (c.get("author") or {}).get("displayName") or "Inconnu"
            when = parse_datetime(c.get("created"))
            body = _text(c.get("body"), 3)
            if body:
                parts.append(f"### {author} — {when.date().isoformat() if when else ''}\n\n{body}")
        return "\n\n".join(parts)

    def _status(self, status_name: str | None, resolution: str | None) -> DocumentStatus:
        mapped = {k.lower(): v for k, v in self.opts.status_map.items()}
        if status_name and status_name.lower() in mapped:
            return mapped[status_name.lower()]
        if resolution and resolution.lower() in {r.lower() for r in self.opts.obsolete_resolutions}:
            return DocumentStatus.OBSOLETE
        return DocumentStatus.ACTIVE

    def _acl(self, project_key: str, security: dict[str, Any] | None) -> list[str]:
        """Security level (most restrictive) > project mapping > connector default.

        An unmapped security level maps to a principal nobody holds, never to ``default_acl``.
        """
        if security:
            for k in (str(security.get("id")), str(security.get("name"))):
                if k in self.opts.security_level_acl:
                    return list(self.opts.security_level_acl[k])
            return [f"jira-security:{security.get('id') or security.get('name')}"]
        if project_key in self.opts.project_acl:
            return list(self.opts.project_acl[project_key])
        return list(self.config.default_acl)

    async def _attachment_event(
        self, key: str, f: dict[str, Any], att: dict[str, Any], issue_doc: SourceDocument
    ) -> ConnectorEvent:
        att_id = f"{key}#attachment-{att.get('id')}"
        size = int(att.get("size") or 0)
        if size > self.opts.max_attachment_bytes or not att.get("content"):
            log.info("jira %s: skipping attachment %s (%d bytes)", self.name, att_id, size)
            return self._seen(att_id)
        try:
            resp = await self._http.get(str(att["content"]))
            raise_for_status(resp)
        except ConnectorError as exc:
            log.warning("jira %s: attachment %s failed: %s", self.name, att_id, exc)
            return self._seen(att_id)
        name = str(att.get("filename") or att.get("id"))
        return self._upsert(
            SourceDocument(
                source_system=self.source_system,
                source_id=att_id,
                title=f"{issue_doc.title} — {name}",
                content=resp.content,
                mime_type=str(att.get("mimeType") or "application/octet-stream"),
                filename=name,
                url=issue_doc.url,
                version=str(att.get("id")),
                status=issue_doc.status,
                owner=(att.get("author") or {}).get("displayName"),
                acl=list(issue_doc.acl),
                source_updated_at=parse_datetime(att.get("created")),
                metadata={**issue_doc.metadata, "attachment_of": key, "filename": name},
            )
        )


# --------------------------------------------------------------------------- helpers


def _name(obj: Any) -> str | None:
    if isinstance(obj, dict):
        value = obj.get("name") or obj.get("value") or obj.get("displayName")
        return str(value) if value else None
    return str(obj) if obj else None


def _text(body: Any, heading_offset: int) -> str:
    """ADF (Cloud v3) -> markdown; wiki text (Data Center v2) kept as text."""
    if isinstance(body, dict):
        return adf_to_markdown(body, heading_offset)
    return wiki_to_markdown(body, heading_offset)


def _value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, dict):
        if v.get("type") == "doc":
            return adf_to_markdown(v)
        return _name(v) or v.get("key")
    if isinstance(v, list):
        return [_value(i) for i in v]
    return v
