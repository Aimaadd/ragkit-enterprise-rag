"""SQL connector: each row of a query becomes a markdown document (catalogs, FAQ tables...)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ragkit.connectors._common import (
    LocalConnector,
    parse_options,
    sha_prefix,
    split_principals,
)
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError, optional_import
from ragkit.core.models import ConnectorEvent, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
_SINCE = re.compile(r":since\b")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class SqlDatabaseOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str  # SQLAlchemy URL; async drivers (postgresql+asyncpg, sqlite+aiosqlite) supported
    query: str
    id_column: str
    title_column: str | None = None
    content_columns: list[str] = Field(min_length=1)
    render: Literal["fields", "text"] = "fields"  # 'fields': "Field: value" lines; 'text': raw
    updated_at_column: str | None = None
    acl_column: str | None = None  # comma-separated string or array
    metadata_columns: list[str] = Field(default_factory=list)
    url_template: str | None = None  # "https://crm/{id}" (any selected column can be used)
    mime_type: str = "text/markdown"
    # how the ':since' bind parameter is typed: 'auto' = ISO string on SQLite, datetime elsewhere
    since_as: Literal["auto", "datetime", "iso", "epoch"] = "auto"

    @field_validator("query")
    @classmethod
    def _read_only(cls, query: str) -> str:
        if not re.match(r"^\s*(select|with)\b", query, flags=re.I):
            raise ValueError("query must be a SELECT (or WITH ...) statement")
        return query

    @model_validator(mode="after")
    def _identifiers(self) -> SqlDatabaseOptions:
        names = [self.id_column, self.title_column, self.updated_at_column, self.acl_column]
        for name in [*names, *self.content_columns, *self.metadata_columns]:
            if name is not None and not _IDENT.match(name):
                raise ValueError(f"invalid column name: {name!r}")
        return self


def _sort_key(value: Any) -> Any:
    """Comparable form of an updated_at value (naive UTC datetime, number or string)."""
    if isinstance(value, datetime):
        return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, int | float | Decimal):
        return float(value)
    text = str(value).strip()
    if _NUMBER.match(text):
        return float(text)
    try:
        return _sort_key(datetime.fromisoformat(text))
    except ValueError:
        return text


def _cursor_text(value: Any) -> str:
    key = _sort_key(value)
    return key.isoformat() if isinstance(key, datetime) else str(key)


def _render_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, list | tuple | set):
        return ", ".join(_render_value(v) for v in value)
    return str(value).strip()


@register("connector", "sql_database")
class SqlDatabaseConnector(LocalConnector):
    """Runs ``query`` on every sync.

    * ``updated_at_column`` + ``:since`` in the query: incremental. Changed rows come from
      ``query``; the full id list (for SEEN / deletion detection) comes from the same query
      wrapped in ``SELECT id, updated_at FROM (...)`` evaluated with ``since`` = epoch.
      Prefer ``updated_at >= :since`` so rows sharing the last timestamp are not missed.
    * ``updated_at_column`` without ``:since``: full listing, unchanged rows yield SEEN.
    * neither: every row is an UPSERT (version = content hash, the pipeline dedupes).
    """

    source_system = "sql_database"
    emits_deletes = False

    def __init__(self, config: ConnectorConfig):
        super().__init__(config)
        self.options = parse_options(SqlDatabaseOptions, config)
        self.incremental = bool(_SINCE.search(self.options.query))
        if self.incremental and not self.options.updated_at_column:
            raise ConnectorError(
                f"connector '{config.name}': a ':since' query requires updated_at_column"
            )
        self._engine: Any = None
        self._is_async = False

    # ------------------------------------------------------------------ engine

    def _get_engine(self) -> Any:
        if self._engine is None:
            sa = optional_import("sqlalchemy", "sql")
            try:
                url = sa.engine.make_url(self.options.url)
                self._is_async = bool(url.get_dialect().is_async)
                if self._is_async:
                    asyncio_ext = optional_import("sqlalchemy.ext.asyncio", "sql")
                    self._engine = asyncio_ext.create_async_engine(url, pool_pre_ping=True)
                else:
                    self._engine = sa.create_engine(url, pool_pre_ping=True)
            except Exception as exc:
                raise ConnectorError(f"cannot create database engine: {exc}") from exc
        return self._engine

    @property
    def _dialect(self) -> str:
        return self._get_engine().dialect.name

    async def _fetch_rows(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        sa = optional_import("sqlalchemy", "sql")
        engine = self._get_engine()
        stmt = sa.text(sql)
        try:
            if self._is_async:
                async with engine.connect() as conn:
                    result = await conn.execute(stmt, params)
                    return [dict(r) for r in result.mappings().all()]

            def run() -> list[dict[str, Any]]:
                with engine.connect() as conn:
                    return [dict(r) for r in conn.execute(stmt, params).mappings().all()]

            return await asyncio.to_thread(run)
        except Exception as exc:
            raise ConnectorError(f"database query failed: {exc}") from exc

    # ------------------------------------------------------------------ helpers

    def _bind_since(self, since: Any) -> Any:
        """Typed value for ``:since`` from a cursor string (or None = epoch)."""
        mode = self.options.since_as
        if mode == "auto":
            mode = "iso" if self._dialect == "sqlite" else "datetime"
        if since is None:
            value: Any = _EPOCH.replace(tzinfo=None)
        else:
            value = _sort_key(since)
        if not isinstance(value, datetime):  # numeric or opaque cursor: pass through
            return value
        if mode == "iso":
            return value.isoformat(sep=" ")
        if mode == "epoch":
            return value.replace(tzinfo=UTC).timestamp()
        return value.replace(tzinfo=UTC)

    def _render(self, row: dict[str, Any], title: str) -> str:
        opts = self.options
        values = [(c, _render_value(row.get(c))) for c in opts.content_columns]
        values = [(c, v) for c, v in values if v]
        if opts.render == "text":
            return "\n\n".join(v for _, v in values)
        body = "\n\n".join(f"{c}: {v}" for c, v in values)
        return f"# {title}\n\n{body}" if title else body

    def _document(self, row: dict[str, Any]) -> SourceDocument:
        opts = self.options
        source_id = _render_value(row.get(opts.id_column))
        if not source_id:
            raise ValueError("empty id")
        title = _render_value(row.get(opts.title_column)) if opts.title_column else ""
        title = title or f"{self.config.name} {source_id}"
        content = self._render(row, title).encode("utf-8")
        url = None
        if opts.url_template:
            try:
                url = opts.url_template.format_map({**row, "id": source_id})
            except (KeyError, IndexError, ValueError) as exc:
                log.warning("url_template failed for %s: %s", source_id, exc)
        acl = split_principals(row.get(opts.acl_column)) if opts.acl_column else []
        updated = row.get(opts.updated_at_column) if opts.updated_at_column else None
        source_updated_at = updated if isinstance(updated, datetime) else None
        metadata = {c: self._jsonable(row.get(c)) for c in opts.metadata_columns}
        return SourceDocument(
            source_system=self.source_system,
            source_id=source_id,
            title=title,
            content=content,
            mime_type=opts.mime_type,
            filename=f"{source_id}.md" if opts.mime_type == "text/markdown" else None,
            url=url,
            version=sha_prefix(content),
            source_updated_at=source_updated_at,
            acl=acl,
            metadata=self._merge_metadata(metadata),
        )

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if isinstance(value, datetime | date):
            return value.isoformat()
        if isinstance(value, Decimal):
            return float(value)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value

    # ------------------------------------------------------------------ connector API

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        opts = self.options
        id_col, upd_col = opts.id_column, opts.updated_at_column
        since_key = _sort_key(cursor) if cursor else None

        # 1. which rows exist (and when were they last updated)?
        listing: dict[str, Any] = {}
        if self.incremental:
            wrapped = f"SELECT {id_col}, {upd_col} FROM ({opts.query}) AS ragkit_q"  # noqa: S608
            rows = await self._fetch_rows(wrapped, {"since": self._bind_since(None)})
            listing = {_render_value(r[id_col]): r[upd_col] for r in rows}
            changed_rows = await self._fetch_rows(
                opts.query, {"since": self._bind_since(cursor if cursor else None)}
            )
        else:
            changed_rows = await self._fetch_rows(opts.query, {})
        if not self.incremental:
            if upd_col:
                listing = {_render_value(r.get(id_col)): r.get(upd_col) for r in changed_rows}
            else:
                listing = {_render_value(r.get(id_col)): None for r in changed_rows}

        by_id = {_render_value(r.get(id_col)): r for r in changed_rows}
        failed = False
        emitted: set[str] = set()
        for source_id in listing:
            if not source_id:
                log.warning("Ignoring a row with an empty %s", id_col)
                continue
            row = by_id.get(source_id)
            unchanged = False
            if row is None:
                unchanged = True  # incremental: not returned by the :since query
            elif not self.incremental and upd_col and since_key is not None:
                try:
                    unchanged = _sort_key(row.get(upd_col)) <= since_key
                except TypeError:
                    unchanged = False
            if unchanged:
                emitted.add(source_id)
                yield self._seen(source_id)
                continue
            try:
                document = self._document(row or {})
            except Exception as exc:
                log.error("Skipping row %s: %s", source_id, exc)
                failed = True
                continue
            emitted.add(source_id)
            yield self._upsert(document)

        if failed:
            self._next_cursor = cursor  # retry the failed rows next time
        elif upd_col:
            values = [v for v in listing.values() if v is not None]
            try:
                newest = max(values, key=_sort_key) if values else None
            except TypeError:
                newest = None
            self._next_cursor = _cursor_text(newest) if newest is not None else cursor
        else:
            self._next_cursor = None

    async def healthcheck(self) -> bool:
        try:
            await self._fetch_rows("SELECT 1 AS ok", {})
        except Exception:
            return False
        return True

    async def aclose(self) -> None:
        if self._engine is not None:
            if self._is_async:
                await self._engine.dispose()
            else:
                await asyncio.to_thread(self._engine.dispose)
            self._engine = None
