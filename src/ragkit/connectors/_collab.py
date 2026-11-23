"""Helpers shared by the collaboration-suite connectors (SharePoint, Google Drive,
Confluence, Notion): option validation, ACL principal mapping, cursor/retry state."""

from __future__ import annotations

import json
import mimetypes
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, ClassVar, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.interfaces import Connector
from ragkit.core.models import PUBLIC_PRINCIPAL, ConnectorEvent, EventKind, SourceDocument
from ragkit.core.observability import get_logger

log = get_logger(__name__)

_M = TypeVar("_M", bound=BaseModel)
DEFAULT_PRINCIPAL_FORMAT = {"user": "user:{id}", "group": "group:{id}"}


class SourceHTTPError(ConnectorError):
    """Non-2xx answer from a source API (carries the status for callers that branch on it)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def raise_for_status(resp: httpx.Response) -> None:
    if resp.is_success:
        return
    snippet = resp.text[:300] if resp.content else ""
    raise SourceHTTPError(
        resp.status_code,
        f"HTTP {resp.status_code} for {resp.request.method} {resp.url}: {snippet}",
    )


def json_or_raise(resp: httpx.Response) -> Any:
    raise_for_status(resp)
    try:
        return resp.json()
    except ValueError as exc:
        raise ConnectorError(f"Invalid JSON from {resp.request.url}") from exc


# --------------------------------------------------------------------------- options


class CollabOptions(BaseModel):
    """Options common to all collaboration connectors."""

    model_config = ConfigDict(extra="forbid")

    principal_mapping: dict[str, str | list[str]] = Field(default_factory=dict)
    principal_format: dict[str, str] = Field(default_factory=dict, validate_default=True)
    org_wide_principal: str = PUBLIC_PRINCIPAL
    anonymous_principal: str = PUBLIC_PRINCIPAL  # 'anyone with the link' sharing
    max_file_mb: float = Field(default=50.0, gt=0)
    max_retries: int = Field(default=5, ge=0)
    timeout: float = Field(default=60.0, gt=0)
    rate_limit_per_sec: float | None = Field(default=None, gt=0)

    @field_validator("principal_format")
    @classmethod
    def _fill_formats(cls, value: dict[str, str]) -> dict[str, str]:
        merged = {**DEFAULT_PRINCIPAL_FORMAT, **value}
        for kind, fmt in merged.items():
            if "{id}" not in fmt:
                raise ValueError(f"principal_format.{kind} must contain the '{{id}}' placeholder")
        return merged

    @property
    def max_bytes(self) -> int:
        return int(self.max_file_mb * 1024 * 1024)


def parse_options(model: type[_M], config: ConnectorConfig) -> _M:
    """Validate ``config.options`` and turn pydantic errors into a readable ConnectorError."""
    try:
        return model.model_validate(config.options)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConnectorError(f"Connector '{config.name}': invalid options: {details}") from exc


class AclMapper:
    """Maps source principals to ragkit principals.

    ``principal_mapping`` wins (matched case-insensitively on any candidate identifier);
    otherwise ``principal_format`` is applied to the first candidate.
    """

    def __init__(self, options: CollabOptions):
        self._mapping = {
            k.strip().lower(): ([v] if isinstance(v, str) else list(v))
            for k, v in options.principal_mapping.items()
        }
        self._formats = options.principal_format
        self.org_wide = options.org_wide_principal

    def lookup(self, key: str) -> list[str] | None:
        """Explicit ``principal_mapping`` entry for ``key`` (case-insensitive), if any."""
        hit = self._mapping.get(key.strip().lower())
        return list(hit) if hit is not None else None

    def principals(self, kind: str, *candidates: str | None) -> list[str]:
        """``kind`` is 'user' or 'group'; candidates ordered by preference (email, id, ...)."""
        ids = [c.strip().lower() if "@" in c else c.strip() for c in candidates if c and c.strip()]
        for c in ids:
            hit = self._mapping.get(c.lower())
            if hit is not None:
                return list(hit)
        if not ids:
            return []
        fmt = self._formats.get(kind, "{id}")
        return [fmt.format(id=ids[0])]


def dedupe(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if i))


# --------------------------------------------------------------------------- state


def load_cursor(cursor: str | None) -> dict[str, Any]:
    """Decode a JSON cursor; an unreadable cursor means 'start over' (never a crash)."""
    if not cursor:
        return {}
    try:
        data = json.loads(cursor)
    except ValueError:
        log.warning("Ignoring unreadable cursor %r: full sync", cursor[:40])
        return {}
    return data if isinstance(data, dict) else {}


def dump_cursor(state: dict[str, Any]) -> str:
    return json.dumps(state, separators=(",", ":"), sort_keys=True)


class RetryState:
    """Items that failed during a sync, retried at the next one (bounded attempts)."""

    MAX_ATTEMPTS = 5

    def __init__(self, raw: dict[str, int] | None = None):
        self._attempts: dict[str, int] = {k: int(v) for k, v in (raw or {}).items()}
        self._failed: dict[str, int] = {}
        self._done: set[str] = set()

    def pending(self) -> list[str]:
        return [k for k in self._attempts if k not in self._done and k not in self._failed]

    def succeeded(self, item_id: str) -> None:
        self._done.add(item_id)
        self._failed.pop(item_id, None)

    def failed(self, item_id: str) -> None:
        attempts = self._attempts.get(item_id, 0) + 1
        self._done.discard(item_id)
        if attempts >= self.MAX_ATTEMPTS:
            log.error("Giving up on %s after %d attempts", item_id, attempts)
            self._done.add(item_id)
            return
        self._failed[item_id] = attempts

    def dump(self) -> dict[str, int]:
        """Failed items + items never attempted during this run (carried over as-is)."""
        carried = {k: v for k, v in self._attempts.items() if k not in self._done}
        return {**carried, **self._failed}


def parse_dt(value: str | None) -> datetime | None:
    """Parse ISO-8601 timestamps from APIs (Z suffix, 7-digit fractions)."""
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    match = re.match(r"^(.*?\.\d{6})\d+(.*)$", text)
    if match:
        text = match.group(1) + match.group(2)
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def guess_mime(filename: str | None, fallback: str = "application/octet-stream") -> str:
    if filename:
        guessed, _ = mimetypes.guess_type(filename)
        if guessed:
            return guessed
    return fallback


def normalize_extensions(exts: list[str] | None) -> set[str] | None:
    if not exts:
        return None
    return {e.lower().lstrip(".") for e in exts}


def extension_of(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


# --------------------------------------------------------------------------- connector base


class CollabConnector(Connector):
    """Connector base adding event factories and metadata merging."""

    emits_deletes: ClassVar[bool] = False

    def _upsert(self, doc: SourceDocument) -> ConnectorEvent:
        doc.metadata = {**self.config.metadata, **doc.metadata}
        return ConnectorEvent(
            kind=EventKind.UPSERT,
            connector=self.name,
            source_system=self.source_system,
            source_id=doc.source_id,
            document=doc,
        )

    def _delete(self, source_id: str) -> ConnectorEvent:
        return ConnectorEvent(
            kind=EventKind.DELETE,
            connector=self.name,
            source_system=self.source_system,
            source_id=source_id,
        )

    def _seen(self, source_id: str) -> ConnectorEvent:
        return ConnectorEvent(
            kind=EventKind.SEEN,
            connector=self.name,
            source_system=self.source_system,
            source_id=source_id,
        )

    def _warn_acl_unknown(self, source_id: str, reason: str) -> None:
        log.warning(
            "[%s] ACL of %s could not be determined (%s): falling back to default_acl %s",
            self.name,
            source_id,
            reason,
            self.config.default_acl,
        )
