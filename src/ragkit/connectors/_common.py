"""Helpers shared by the local/generic connectors (filesystem, s3, web, sql_database, imap)."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import posixpath
import re
from collections.abc import Iterable
from datetime import UTC, date, datetime
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.interfaces import Connector
from ragkit.core.models import ConnectorEvent, EventKind, SourceDocument
from ragkit.core.observability import get_logger

log = get_logger(__name__)

M = TypeVar("M", bound=BaseModel)

# --------------------------------------------------------------------------- mime

MIME_OVERRIDES: dict[str, str] = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".eml": "message/rfc822",
    ".csv": "text/csv",
    ".txt": "text/plain",
    ".json": "application/json",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".html": "text/html",
    ".htm": "text/html",
    ".pdf": "application/pdf",
}
DEFAULT_MIME = "application/octet-stream"


def guess_mime(name: str, default: str = DEFAULT_MIME) -> str:
    """MIME type from a file name/URL path: overrides first, then ``mimetypes``."""
    ext = posixpath.splitext(name.lower())[1]
    if ext in MIME_OVERRIDES:
        return MIME_OVERRIDES[ext]
    return mimetypes.guess_type(name)[0] or default


# --------------------------------------------------------------------------- cursors


def encode_ts(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def decode_ts(cursor: str | None) -> datetime | None:
    """Parse an ISO cursor; an unparsable cursor means 'full sync' (None)."""
    if not cursor:
        return None
    try:
        value = datetime.fromisoformat(cursor)
    except ValueError:
        log.warning("Ignoring invalid timestamp cursor %r, doing a full sync", cursor)
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def encode_json_cursor(data: dict[str, Any]) -> str:
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def decode_json_cursor(cursor: str | None) -> dict[str, Any]:
    """Parse a JSON cursor; invalid or missing -> empty dict (full sync)."""
    if not cursor:
        return {}
    try:
        data = json.loads(cursor)
    except ValueError:
        log.warning("Ignoring invalid JSON cursor, doing a full sync")
        return {}
    return data if isinstance(data, dict) else {}


# --------------------------------------------------------------------------- glob

def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a glob (``**`` crosses directories, ``*``/``?`` do not) to a regex."""
    pattern = pattern.lstrip("/")
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern.startswith("**", i):
                i += 2
                if i < n and pattern[i] == "/":
                    out.append("(?:.*/)?")
                    i += 1
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 2)
            if j == -1:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("".join(out) + r"\Z", re.DOTALL)


class GlobFilter:
    """Include/exclude matching on posix relative paths.

    A pattern without ``/`` also matches the basename at any depth (``*.pdf`` matches
    ``a/b/c.pdf``), like gitignore.
    """

    def __init__(self, include: Iterable[str] = ("**/*",), exclude: Iterable[str] = ()):
        self._include = [self._compile(p) for p in include]
        self._exclude = [self._compile(p) for p in exclude]

    @staticmethod
    def _compile(pattern: str) -> tuple[re.Pattern[str], bool]:
        return glob_to_regex(pattern), "/" not in pattern.strip("/")

    @staticmethod
    def _hit(rules: list[tuple[re.Pattern[str], bool]], path: str) -> bool:
        base = posixpath.basename(path)
        return any(rx.match(path) or (basename_only and rx.match(base)) for rx, basename_only in rules)

    def excluded(self, path: str) -> bool:
        return self._hit(self._exclude, path)

    def included(self, path: str) -> bool:
        return self._hit(self._include, path)

    def matches(self, path: str) -> bool:
        return self.included(path) and not self.excluded(path)

    def prune_dir(self, rel_dir: str) -> bool:
        """True when every path under ``rel_dir`` is excluded (so a walk can skip it)."""
        probe = f"{rel_dir}/__probe__" if rel_dir else "__probe__"
        return any(rx.match(probe) for rx, basename_only in self._exclude if not basename_only)


# --------------------------------------------------------------------------- misc


def parse_options(model: type[M], config: ConnectorConfig) -> M:
    """Validate ``config.options`` with a pydantic model; raise a readable ConnectorError."""
    try:
        return model.model_validate(config.options)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'options'}: {e['msg']}" for e in exc.errors()
        )
        raise ConnectorError(
            f"Invalid options for connector '{config.name}' ({config.type}): {details}"
        ) from exc


def sha_prefix(data: bytes, length: int = 16) -> str:
    return hashlib.sha256(data).hexdigest()[:length]


def humanize(stem: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", stem)).strip()
    return text[:1].upper() + text[1:] if text else stem


_HEADING_RE = re.compile(r"^#[ \t]+(.+?)[ \t#]*$")


def first_markdown_heading(content: bytes) -> str | None:
    in_fence = False
    for line in content[:65536].decode("utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
        elif not in_fence and (m := _HEADING_RE.match(line)):
            return m.group(1).strip() or None
    return None


def derive_title(filename: str, content: bytes, mime_type: str | None = None) -> str:
    """First ``# `` heading for markdown, else the humanized file stem."""
    if mime_type == "text/markdown" or filename.lower().endswith((".md", ".markdown")):
        heading = first_markdown_heading(content)
        if heading:
            return heading
    return humanize(posixpath.splitext(posixpath.basename(filename))[0] or filename)


def parse_date(value: Any) -> date | None:
    """Accept a date, datetime or ``YYYY-MM-DD`` string."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip()[:10])
    raise ValueError(f"invalid date: {value!r}")


def split_principals(value: Any) -> list[str]:
    """Principals from a comma-separated string or a list; blanks removed, order kept."""
    if value is None:
        return []
    items = value.split(",") if isinstance(value, str) else list(value)
    seen: dict[str, None] = {}
    for item in items:
        text = str(item).strip()
        if text:
            seen[text] = None
    return list(seen)


class LocalConnector(Connector):
    """Base with the event/metadata helpers shared by the connectors of this package."""

    def _event(
        self,
        kind: EventKind,
        source_id: str,
        document: SourceDocument | None = None,
        acl: list[str] | None = None,
    ) -> ConnectorEvent:
        return ConnectorEvent(
            kind=kind,
            connector=self.name,
            source_system=self.source_system,
            source_id=source_id,
            document=document,
            acl=acl,
        )

    def _upsert(self, document: SourceDocument) -> ConnectorEvent:
        return self._event(EventKind.UPSERT, document.source_id, document)

    def _seen(self, source_id: str) -> ConnectorEvent:
        return self._event(EventKind.SEEN, source_id)

    def _merge_metadata(self, *extra: dict[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, Any] = dict(self.config.metadata)
        for item in extra:
            if item:
                merged.update(item)
        return merged
