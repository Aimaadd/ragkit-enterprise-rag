"""ServiceNow connector: Knowledge articles (``kb_knowledge``) and, optionally, resolved
incidents / problems or any other table, through the Table API.

Authentication: basic (``username``/``password``), static bearer (``access_token``) or OAuth
(``client_id``/``client_secret``, with ``username``/``password`` for the password grant).
"""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ragkit.connectors._common import (
    LocalConnector,
    decode_json_cursor,
    encode_json_cursor,
    parse_options,
    split_principals,
)
from ragkit.connectors._http import HttpClient, raise_for_status
from ragkit.connectors._markdown import MarkdownDoc, html_to_markdown, parse_datetime
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, DocumentStatus, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

_ORDERBY_RE = re.compile(r"\^?ORDERBY(?:DESC)?\w+", re.I)
DEFAULT_WORKFLOW_MAP = {
    "published": DocumentStatus.ACTIVE,
    "pending_retirement": DocumentStatus.ACTIVE,
    "retired": DocumentStatus.OBSOLETE,
    "outdated": DocumentStatus.OBSOLETE,
    "draft": DocumentStatus.DRAFT,
    "review": DocumentStatus.DRAFT,
    "pending_publish": DocumentStatus.DRAFT,
}


@dataclass(frozen=True)
class _Profile:
    """Which fields to request / render for a table. Unknown tables use ``_GENERIC``."""

    fields: tuple[str, ...]
    meta_rows: tuple[tuple[str, str], ...] = ()  # (label, field)
    sections: tuple[tuple[str, str], ...] = ()  # (heading, html-or-text field)
    title_field: str = "short_description"
    html_fields: frozenset[str] = field(default_factory=frozenset)


_PROFILES: dict[str, _Profile] = {
    "kb_knowledge": _Profile(
        fields=(
            "number", "short_description", "text", "wiki", "workflow_state", "valid_to",
            "kb_knowledge_base", "kb_category", "author", "language", "active", "published",
            "can_read_user_criteria", "cannot_read_user_criteria",
        ),  # fmt: skip
        meta_rows=(
            ("Base de connaissances", "kb_knowledge_base"),
            ("Catégorie", "kb_category"),
            ("Statut", "workflow_state"),
            ("Valide jusqu'au", "valid_to"),
            ("Auteur", "author"),
            ("Publié le", "published"),
            ("Mis à jour", "sys_updated_on"),
        ),
        html_fields=frozenset({"text"}),
    ),
    "incident": _Profile(
        fields=(
            "number", "short_description", "description", "close_notes", "state", "category",
            "priority", "assignment_group", "opened_at", "resolved_at",
        ),  # fmt: skip
        meta_rows=(
            ("État", "state"),
            ("Catégorie", "category"),
            ("Priorité", "priority"),
            ("Groupe d'affectation", "assignment_group"),
            ("Ouvert le", "opened_at"),
            ("Résolu le", "resolved_at"),
        ),
        sections=(("Description", "description"), ("Notes de résolution", "close_notes")),
    ),
    "problem": _Profile(
        fields=(
            "number", "short_description", "description", "cause_notes", "fix_notes",
            "work_around", "state", "category", "priority", "assignment_group", "opened_at",
        ),  # fmt: skip
        meta_rows=(
            ("État", "state"),
            ("Catégorie", "category"),
            ("Priorité", "priority"),
            ("Groupe d'affectation", "assignment_group"),
            ("Ouvert le", "opened_at"),
        ),
        sections=(
            ("Description", "description"),
            ("Cause", "cause_notes"),
            ("Solution de contournement", "work_around"),
            ("Résolution", "fix_notes"),
        ),
    ),
}
_GENERIC = _Profile(
    fields=("number", "short_description", "description", "state"),
    meta_rows=(("État", "state"),),
    sections=(("Description", "description"),),
)


class ServiceNowOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_url: str
    username: str | None = None
    password: str | None = None
    access_token: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    tables: list[str] = Field(default_factory=lambda: ["kb_knowledge"])
    query: str | None = None  # encoded query, applied to every table
    table_queries: dict[str, str] = Field(default_factory=dict)  # per-table override
    fields: list[str] = Field(default_factory=list)  # extra fields to fetch (added to metadata)
    page_size: int = Field(100, ge=1, le=10000)
    workflow_state_map: dict[str, DocumentStatus] = Field(default_factory=dict)
    user_criteria_acl: dict[str, list[str]] = Field(default_factory=dict)  # criteria sys_id
    knowledge_base_acl: dict[str, list[str]] = Field(default_factory=dict)  # KB name or sys_id
    table_acl: dict[str, list[str]] = Field(default_factory=dict)  # non-KB tables
    kb_url_template: str = "{instance}/kb_view.do?sysparm_article={number}"
    lookback_minutes: int = Field(5, ge=0)
    rate_limit_per_sec: float | None = None
    verify_ssl: bool = True

    @model_validator(mode="after")
    def _auth(self) -> ServiceNowOptions:
        if not self.tables:
            raise ValueError("`tables` must not be empty")
        if self.access_token:
            return self
        if self.client_id and self.client_secret:
            return self
        if self.username and self.password:
            return self
        raise ValueError(
            "set `username`+`password` (basic), `access_token` (bearer) or "
            "`client_id`+`client_secret` (OAuth)"
        )


@register("connector", "servicenow")
class ServiceNowConnector(LocalConnector):
    """ServiceNow knowledge articles (and optional incident/problem resolutions) as markdown."""

    source_system: ClassVar[str] = "servicenow"
    emits_deletes: ClassVar[bool] = False

    def __init__(
        self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(config)
        self.opts = parse_options(ServiceNowOptions, config)
        self.instance = self.opts.instance_url.rstrip("/")
        o = self.opts
        use_oauth = bool(o.client_id and o.client_secret) and not o.access_token
        self._token: str | None = None
        self._token_expiry = 0.0
        self._token_http = HttpClient(self.instance, transport=transport, verify=o.verify_ssl)
        if o.access_token:
            headers = {"Authorization": f"Bearer {o.access_token}"}
        else:
            headers = {}
        self._http = HttpClient(
            self.instance,
            headers={"Accept": "application/json", **headers},
            auth=(o.username, o.password)
            if (not use_oauth and not o.access_token and o.username and o.password)
            else None,
            auth_headers=self._oauth_headers if use_oauth else None,
            rate_limit_per_sec=o.rate_limit_per_sec,
            verify=o.verify_ssl,
            transport=transport,
        )
        self._workflow_map = {
            **DEFAULT_WORKFLOW_MAP,
            **{k.lower(): v for k, v in o.workflow_state_map.items()},
        }

    async def aclose(self) -> None:
        await self._http.aclose()
        await self._token_http.aclose()

    async def healthcheck(self) -> bool:
        try:
            resp = await self._http.get(
                f"/api/now/table/{self.opts.tables[0]}", params={"sysparm_limit": 1}
            )
            return resp.is_success
        except ConnectorError:
            return False

    # ------------------------------------------------------------------ auth

    async def _oauth_headers(self) -> dict[str, str]:
        if not self._token or time.monotonic() >= self._token_expiry:
            o = self.opts
            data = {"client_id": o.client_id, "client_secret": o.client_secret}
            if o.username and o.password:
                data |= {"grant_type": "password", "username": o.username, "password": o.password}
            else:
                data["grant_type"] = "client_credentials"
            resp = await self._token_http.post("/oauth_token.do", data=data)
            raise_for_status(resp)
            body = resp.json()
            if "access_token" not in body:
                raise ConnectorError(f"ServiceNow OAuth: no access_token in response: {body}")
            self._token = str(body["access_token"])
            self._token_expiry = time.monotonic() + max(30.0, float(body.get("expires_in", 1800)) - 60)
        return {"Authorization": f"Bearer {self._token}"}

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        started = datetime.now(UTC)
        state = decode_json_cursor(cursor)
        next_state: dict[str, str] = {}
        for table in self.opts.tables:
            since = parse_datetime(state.get(table))
            max_seen, failed_floor = since, None
            handled: set[str] = set()
            profile = _PROFILES.get(table, _GENERIC)
            fields = list(dict.fromkeys([*profile.fields, *self.opts.fields, "sys_id", "sys_updated_on"]))

            async for rec in self._records(table, self._query(table, since), fields):
                if not isinstance(rec, dict) or not (sys_id := _raw(rec, "sys_id")):
                    log.error("servicenow %s: ignoring malformed %s record", self.name, table)
                    continue
                source_id = f"{table}:{sys_id}"
                updated = parse_datetime(_raw(rec, "sys_updated_on"))
                handled.add(sys_id)
                try:
                    event = self._upsert(self._document(table, profile, rec))
                except Exception as exc:
                    log.error("servicenow %s: skipping %s: %s", self.name, source_id, exc)
                    event = self._seen(source_id)
                    if updated and (failed_floor is None or updated < failed_floor):
                        failed_floor = updated
                else:
                    if updated and (max_seen is None or updated > max_seen):
                        max_seen = updated
                yield event

            if since is not None:  # reconciliation: ids only
                async for rec in self._records(
                    table, self._query(table, None, order="sys_id"), ["sys_id", "sys_updated_on"]
                ):
                    sys_id = _raw(rec, "sys_id")
                    if sys_id not in handled:
                        yield self._seen(f"{table}:{sys_id}")

            next_since = max_seen or started
            if failed_floor and failed_floor < next_since:
                next_since = failed_floor
            next_state[table] = next_since.strftime("%Y-%m-%d %H:%M:%S")
        self._next_cursor = encode_json_cursor(next_state)

    def _query(self, table: str, since: datetime | None, order: str = "sys_updated_on") -> str:
        user_query = self.opts.table_queries.get(table, self.opts.query) or ""
        parts = [_ORDERBY_RE.sub("", user_query).strip("^ ")]
        if since is not None:
            floor = since - timedelta(minutes=self.opts.lookback_minutes)
            parts.append(f"sys_updated_on>={floor.astimezone(UTC):%Y-%m-%d %H:%M:%S}")
        parts.append(f"ORDERBY{order}")
        if order != "sys_id":
            parts.append("ORDERBYsys_id")
        return "^".join(p for p in parts if p)

    async def _records(
        self, table: str, query: str, fields: list[str]
    ) -> AsyncIterator[dict[str, Any]]:
        limit, offset = self.opts.page_size, 0
        while True:
            data = await self._http.get_json(
                f"/api/now/table/{table}",
                params={
                    "sysparm_query": query,
                    "sysparm_fields": ",".join(fields),
                    "sysparm_limit": limit,
                    "sysparm_offset": offset,
                    "sysparm_display_value": "all",
                    "sysparm_exclude_reference_link": "true",
                },
            )
            if "result" not in data:
                raise ConnectorError(f"ServiceNow table '{table}': unexpected answer {str(data)[:200]}")
            rows = data["result"]
            for rec in rows:
                yield rec
            if len(rows) < limit:
                return
            offset += limit

    # ------------------------------------------------------------------ documents

    def _document(self, table: str, profile: _Profile, rec: dict[str, Any]) -> SourceDocument:
        sys_id = _raw(rec, "sys_id")
        number = _raw(rec, "number") or sys_id
        title = _raw(rec, profile.title_field) or number
        updated_raw = _raw(rec, "sys_updated_on")
        rows = [(label, _disp(rec, fld)) for label, fld in profile.meta_rows]
        md = MarkdownDoc(f"{number} {title}").table(rows)

        if table == "kb_knowledge":
            body = html_to_markdown(_raw(rec, "text"), heading_offset=1) or html_to_markdown(
                _raw(rec, "wiki"), heading_offset=1
            )
            md.add(body)
            status = self._kb_status(rec)
            acl = self._kb_acl(rec)
            url = self.opts.kb_url_template.format(instance=self.instance, number=number, sys_id=sys_id)
            valid_to = parse_datetime(_raw(rec, "valid_to"))
        else:
            for heading, fld in profile.sections:
                raw = _raw(rec, fld)
                md.section(heading, html_to_markdown(raw, 2) if _looks_html(raw) else raw)
            state = (_disp(rec, "state") or "").lower()
            status = (
                DocumentStatus.OBSOLETE if state in ("canceled", "cancelled") else DocumentStatus.ACTIVE
            )
            acl = list(self.opts.table_acl.get(table) or self.config.default_acl)
            url = f"{self.instance}/nav_to.do?uri={table}.do?sys_id={sys_id}"
            valid_to = None

        extra = {f: _disp(rec, f) for f in self.opts.fields}
        metadata = self._merge_metadata(
            {
                "table": table,
                "number": number,
                "sys_id": sys_id,
                "knowledge_base": _disp(rec, "kb_knowledge_base"),
                "category": _disp(rec, "kb_category") or _disp(rec, "category"),
                "workflow_state": _raw(rec, "workflow_state") or _raw(rec, "state"),
                **extra,
            }
        )
        return SourceDocument(
            source_system=self.source_system,
            source_id=f"{table}:{sys_id}",
            title=f"{number} {title}",
            content=md.encode(),
            mime_type="text/markdown",
            filename=f"{number}.md",
            url=url,
            version=updated_raw,
            status=status,
            valid_to=valid_to.date() if valid_to else None,
            owner=_disp(rec, "author") or _disp(rec, "assignment_group"),
            language=_raw(rec, "language") or None,
            acl=acl,
            source_updated_at=parse_datetime(updated_raw),
            metadata={k: v for k, v in metadata.items() if v not in (None, "")},
        )

    def _kb_status(self, rec: dict[str, Any]) -> DocumentStatus:
        if (_raw(rec, "active") or "true").lower() == "false":
            return DocumentStatus.OBSOLETE
        state = (_raw(rec, "workflow_state") or "").lower()
        return self._workflow_map.get(state, DocumentStatus.DRAFT)

    def _kb_acl(self, rec: dict[str, Any]) -> list[str]:
        """``can_read_user_criteria`` -> principals through ``user_criteria_acl``.

        Criteria without a mapping become ``servicenow-criteria:<id>`` (granted to nobody), never
        public. ``cannot_read_user_criteria`` (deny rules) cannot be expressed and is ignored.
        """
        criteria = split_principals(_raw(rec, "can_read_user_criteria"))
        if criteria:
            acl: list[str] = []
            for cid in criteria:
                acl += self.opts.user_criteria_acl.get(cid) or [f"servicenow-criteria:{cid}"]
            return list(dict.fromkeys(acl))
        for key in (_disp(rec, "kb_knowledge_base"), _raw(rec, "kb_knowledge_base")):
            if key and key in self.opts.knowledge_base_acl:
                return list(self.opts.knowledge_base_acl[key])
        return list(self.config.default_acl)


# --------------------------------------------------------------------------- helpers


def _raw(rec: dict[str, Any], name: str) -> str:
    """Raw value of a field (``sysparm_display_value=all`` wraps values; plain strings tolerated)."""
    v = rec.get(name)
    if isinstance(v, dict):
        v = v.get("value")
    return "" if v is None else str(v)


def _disp(rec: dict[str, Any], name: str) -> str:
    v = rec.get(name)
    if isinstance(v, dict):
        v = v.get("display_value") or v.get("value")
    return "" if v is None else str(v)


def _looks_html(text: str) -> bool:
    return bool(re.search(r"</?[a-z][^>]*>", text, re.I))
