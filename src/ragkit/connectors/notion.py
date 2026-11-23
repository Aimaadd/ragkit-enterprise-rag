"""Notion connector: pages discovered through the search API, blocks converted to Markdown.

Every sync lists all in-scope pages (cheap: 100 per call) and only re-reads the blocks of those
edited since the last run; the others are reported SEEN so the pipeline reconciles deletions
(``emits_deletes = False``). Notion has no per-page permission API: ``default_acl`` applies.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import Field

from ragkit.connectors._collab import (
    CollabConnector,
    CollabOptions,
    RetryState,
    dump_cursor,
    json_or_raise,
    load_cursor,
    parse_dt,
    parse_options,
)
from ragkit.connectors._http import HttpClient
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError
from ragkit.core.models import ConnectorEvent, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"
MAX_PARENT_HOPS = 50


class NotionOptions(CollabOptions):
    token: str
    notion_version: str = NOTION_VERSION
    root_page_ids: list[str] = Field(default_factory=list)  # page subtrees to index
    database_ids: list[str] = Field(default_factory=list)  # databases (rows + sub-pages)
    include_properties: bool = True  # database properties rendered as a list under the title
    max_block_depth: int = Field(default=8, ge=1)
    rate_limit_per_sec: float | None = Field(default=3.0, gt=0)  # Notion's documented average
    api_base_url: str = NOTION_API


def nid(value: str) -> str:
    """Canonical (dash-less, lowercase) Notion id."""
    return value.replace("-", "").lower()


def _wrap(text: str, marker: str) -> str:
    core = text.strip()
    if not core:
        return text
    lead, trail = text[: len(text) - len(text.lstrip())], text[len(text.rstrip()) :]
    return f"{lead}{marker}{core}{marker}{trail}"


def rich_text(parts: list[dict[str, Any]] | None) -> str:
    """Notion rich text -> inline Markdown."""
    out: list[str] = []
    for part in parts or []:
        text = part.get("plain_text") or ""
        if part.get("type") == "equation":
            text = f"${(part.get('equation') or {}).get('expression', text)}$"
        ann = part.get("annotations") or {}
        if ann.get("code"):
            text = _wrap(text, "`")
        if ann.get("bold"):
            text = _wrap(text, "**")
        if ann.get("italic"):
            text = _wrap(text, "*")
        if ann.get("strikethrough"):
            text = _wrap(text, "~~")
        if (href := part.get("href")) and text.strip():
            text = f"[{text.strip()}]({href})"
        out.append(text)
    return "".join(out)


def _file_url(data: dict[str, Any]) -> str:
    return ((data.get("file") or data.get("external") or {}).get("url")) or data.get("url") or ""


def _cell(cell: list[dict[str, Any]]) -> str:
    return rich_text(cell).replace("|", "\\|").replace("\n", " ")


def _table(rows: list[dict[str, Any]], has_header: bool) -> str:
    cells = [[_cell(c) for c in (r.get("table_row") or {}).get("cells", [])] for r in rows]
    if not cells:
        return ""
    width = max(len(r) for r in cells)
    cells = [r + [""] * (width - len(r)) for r in cells]
    header, body = (cells[0], cells[1:]) if has_header else ([""] * width, cells)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _indent(text: str, prefix: str) -> str:
    return "\n".join(prefix + line if line else line for line in text.split("\n"))


def property_text(prop: dict[str, Any]) -> str:
    """Human-readable value of a database property (empty string when unsupported/empty)."""
    kind = prop.get("type", "")
    value = prop.get(kind)
    if value in (None, [], ""):
        return ""
    if kind in ("title", "rich_text"):
        return rich_text(value)
    if kind in ("select", "status"):
        return value.get("name", "")
    if kind == "multi_select":
        return ", ".join(v.get("name", "") for v in value)
    if kind == "date":
        start, end = value.get("start"), value.get("end")
        return f"{start} → {end}" if end else start or ""
    if kind == "people":
        return ", ".join(p.get("name") or p.get("id", "") for p in value)
    if kind == "checkbox":
        return "yes" if value else "no"
    if kind == "files":
        return ", ".join(f.get("name", "") for f in value)
    if kind == "formula":
        return property_text({"type": value.get("type"), value.get("type", ""): value.get(value.get("type", ""))})
    if kind == "unique_id":
        return f"{value.get('prefix') or ''}{'-' if value.get('prefix') else ''}{value.get('number', '')}"
    if kind in ("number", "url", "email", "phone_number", "created_time", "last_edited_time"):
        return str(value)
    return ""


@register("connector", "notion")
class NotionConnector(CollabConnector):
    """Notion pages and database rows as Markdown documents."""

    source_system = "notion"
    emits_deletes = False

    def __init__(
        self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(config)
        self.opts = parse_options(NotionOptions, config)
        o = self.opts
        self.http = HttpClient(
            o.api_base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {o.token}",
                "Notion-Version": o.notion_version,
                "Content-Type": "application/json",
            },
            timeout=o.timeout,
            max_retries=o.max_retries,
            rate_limit_per_sec=o.rate_limit_per_sec,
            transport=transport,
        )
        self._roots = {nid(i) for i in (*o.root_page_ids, *o.database_ids)}
        self._objects: dict[str, dict[str, Any]] = {}
        self._scope_cache: dict[str, bool] = {}
        self._block_parents: dict[str, dict[str, Any] | None] = {}

    async def aclose(self) -> None:
        await self.http.aclose()

    async def healthcheck(self) -> bool:
        try:
            json_or_raise(await self.http.get("/users/me"))
        except ConnectorError as exc:
            log.warning("[%s] healthcheck failed: %s", self.name, exc)
            return False
        return True

    # ------------------------------------------------------------------ listing

    async def _list_objects(self) -> dict[str, dict[str, Any]]:
        """All pages and databases visible to the integration (search API, paginated)."""
        objects: dict[str, dict[str, Any]] = {}
        body: dict[str, Any] = {"page_size": 100}
        while True:
            data = json_or_raise(await self.http.post("/search", json=body))
            for obj in data.get("results", []):
                if obj.get("object") in ("page", "database"):
                    objects[nid(obj["id"])] = obj
            if not data.get("has_more") or not data.get("next_cursor"):
                return objects
            body = {**body, "start_cursor": data["next_cursor"]}

    @staticmethod
    def _archived(obj: dict[str, Any]) -> bool:
        return bool(obj.get("archived") or obj.get("in_trash"))

    async def _parent_of_block(self, block_id: str) -> dict[str, Any] | None:
        key = nid(block_id)
        if key not in self._block_parents:
            try:
                data = json_or_raise(await self.http.get(f"/blocks/{block_id}"))
                self._block_parents[key] = data.get("parent")
            except ConnectorError:
                self._block_parents[key] = None
        return self._block_parents[key]

    async def _in_scope(self, obj: dict[str, Any]) -> bool:
        """True when the page is (below) a configured root page/database; always True if none."""
        if not self._roots:
            return True
        key = nid(obj["id"])
        if key in self._scope_cache:
            return self._scope_cache[key]
        result = False
        current: dict[str, Any] | None = obj
        for _ in range(MAX_PARENT_HOPS):
            if current is None:
                break
            if nid(current["id"]) in self._roots:
                result = True
                break
            parent = current.get("parent") or {}
            ptype = parent.get("type")
            if ptype in ("page_id", "database_id"):
                current = await self._object(parent[ptype])
            elif ptype == "block_id":
                bp = await self._parent_of_block(parent["block_id"])
                current = await self._object(bp[bp["type"]]) if bp and bp.get("type") in ("page_id", "database_id") else None
            else:
                break
        self._scope_cache[key] = result
        return result

    async def _object(self, object_id: str) -> dict[str, Any] | None:
        key = nid(object_id)
        if key in self._objects:
            return self._objects[key]
        for kind in ("pages", "databases"):
            resp = await self.http.get(f"/{kind}/{object_id}")
            if resp.is_success:
                self._objects[key] = resp.json()
                return self._objects[key]
        return None

    # ------------------------------------------------------------------ sync

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        state = load_cursor(cursor)
        since = parse_dt(state.get("since"))
        retry = RetryState(state.get("retry"))
        self._scope_cache, self._block_parents = {}, {}
        self._objects = await self._list_objects()  # raises: never reconcile on a partial listing

        newest = state.get("since")
        newest_dt = since
        pending = set(retry.pending())
        processed: set[str] = set()
        for obj in list(self._objects.values()):
            if obj.get("object") != "page":
                continue
            pid = obj["id"]
            if self._archived(obj):
                yield self._delete(pid)
                continue
            if not await self._in_scope(obj):
                continue
            edited = parse_dt(obj.get("last_edited_time"))
            if edited and (newest_dt is None or edited > newest_dt):
                newest, newest_dt = obj["last_edited_time"], edited
            unchanged = since is not None and edited is not None and edited < since
            if unchanged and pid not in pending:
                yield self._seen(pid)
                continue
            processed.add(pid)
            try:
                doc = await self._document(obj)
            except Exception as exc:  # one bad page must not abort the sync
                log.error("[%s] page %s failed: %s", self.name, pid, exc)
                retry.failed(pid)
                yield self._seen(pid)  # keep the stale copy instead of reconciling it away
                continue
            retry.succeeded(pid)
            yield self._upsert(doc)
        for pid in pending - processed:  # no longer listed / in scope: nothing left to retry
            retry.succeeded(pid)

        self._next_cursor = dump_cursor({"v": 1, "since": newest, "retry": retry.dump()})

    # ------------------------------------------------------------------ documents

    def _title(self, obj: dict[str, Any]) -> str:
        if obj.get("object") == "database":
            return rich_text(obj.get("title")) or "Untitled"
        for prop in (obj.get("properties") or {}).values():
            if prop.get("type") == "title":
                return rich_text(prop.get("title")).strip() or "Untitled"
        return "Untitled"

    def _breadcrumb(self, obj: dict[str, Any]) -> list[str]:
        """Ancestor titles known from the search listing (no extra API call)."""
        trail: list[str] = []
        current = obj
        for _ in range(MAX_PARENT_HOPS):
            parent = current.get("parent") or {}
            ptype = parent.get("type")
            if ptype not in ("page_id", "database_id"):
                break
            nxt = self._objects.get(nid(parent[ptype]))
            if nxt is None:
                break
            trail.append(self._title(nxt))
            current = nxt
        return list(reversed(trail))

    async def _document(self, page: dict[str, Any]) -> SourceDocument:
        title = self._title(page)
        parent = page.get("parent") or {}
        parts = [f"# {title}"]
        if self.opts.include_properties and parent.get("type") == "database_id":
            props = [
                f"- **{name}:** {text}"
                for name, p in (page.get("properties") or {}).items()
                if p.get("type") != "title" and (text := property_text(p))
            ]
            if props:
                parts.append("\n".join(props))
        body = await self._render(page["id"], 0)
        if body:
            parts.append(body)
        markdown = "\n\n".join(parts) + "\n"
        breadcrumb = self._breadcrumb(page)
        return SourceDocument(
            source_system=self.source_system,
            source_id=page["id"],
            title=title,
            content=markdown.encode("utf-8"),
            mime_type="text/markdown",
            filename=f"{title}.md",
            url=page.get("url"),
            version=page.get("last_edited_time"),
            source_updated_at=parse_dt(page.get("last_edited_time")),
            metadata={
                "page_id": page["id"],
                "parent_type": parent.get("type"),
                "parent_id": parent.get(parent.get("type", "")),
                "breadcrumb": " > ".join(breadcrumb),
                "created_by_id": (page.get("created_by") or {}).get("id"),
                "created_at": page.get("created_time"),
            },
        )

    async def _children(self, block_id: str) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        params: dict[str, Any] = {"page_size": 100}
        while True:
            data = json_or_raise(await self.http.get(f"/blocks/{block_id}/children", params=params))
            blocks += data.get("results", [])
            if not data.get("has_more") or not data.get("next_cursor"):
                return blocks
            params = {**params, "start_cursor": data["next_cursor"]}

    async def _render(self, block_id: str, depth: int) -> str:
        """Render the children of ``block_id`` as Markdown (blocks separated by blank lines)."""
        if depth >= self.opts.max_block_depth:
            log.warning("[%s] block depth limit reached under %s", self.name, block_id)
            return ""
        parts: list[str] = []
        previous_item = False
        number = 0
        for block in await self._children(block_id):
            kind = block.get("type", "")
            number = number + 1 if kind == "numbered_list_item" else 0
            text, is_item = await self._render_block(block, kind, number, depth)
            if not text:
                continue
            if is_item and previous_item:
                parts[-1] += "\n" + text
            else:
                parts.append(text)
            previous_item = is_item
        return "\n\n".join(parts)

    async def _nested(self, block: dict[str, Any], depth: int) -> str:
        if not block.get("has_children"):
            return ""
        return await self._render(block["id"], depth + 1)

    async def _render_block(
        self, block: dict[str, Any], kind: str, number: int, depth: int
    ) -> tuple[str, bool]:
        data = block.get(kind) or {}
        text = rich_text(data.get("rich_text"))

        if kind in ("bulleted_list_item", "numbered_list_item", "to_do", "toggle"):
            if kind == "bulleted_list_item" or kind == "toggle":
                head = f"- {text}"
            elif kind == "numbered_list_item":
                head = f"{number}. {text}"
            else:
                head = f"- [{'x' if data.get('checked') else ' '}] {text}"
            nested = await self._nested(block, depth)
            if nested:
                head += "\n" + _indent(nested.replace("\n\n", "\n"), "   " if kind == "numbered_list_item" else "  ")
            return head, True
        if kind in ("heading_1", "heading_2", "heading_3"):
            out = f"{'#' * int(kind[-1])} {text}"
            nested = await self._nested(block, depth)
            return (f"{out}\n\n{nested}" if nested else out), False
        if kind == "paragraph":
            nested = await self._nested(block, depth)
            return "\n\n".join(p for p in (text, nested) if p), False
        if kind in ("quote", "callout"):
            icon = (data.get("icon") or {}).get("emoji") if kind == "callout" else None
            head = f"{icon} {text}" if icon else text
            nested = await self._nested(block, depth)
            body = "\n\n".join(p for p in (head, nested) if p)
            return _indent(body, "> ") if body else "", False
        if kind == "code":
            lang = data.get("language") or ""
            lang = "" if lang == "plain text" else lang
            caption = rich_text(data.get("caption"))
            code = f"```{lang}\n{text}\n```"
            return (f"{code}\n\n{caption}" if caption else code), False
        if kind == "divider":
            return "---", False
        if kind == "equation":
            return f"$$\n{data.get('expression', '')}\n$$", False
        if kind == "table":
            rows = await self._children(block["id"]) if block.get("has_children") else []
            return _table(rows, bool(data.get("has_column_header"))), False
        if kind in ("column_list", "column"):
            return await self._render_inline(block, depth), False
        if kind == "synced_block":
            source = (data.get("synced_from") or {}).get("block_id")
            if source:
                return await self._render(source, depth + 1), False
            return await self._nested(block, depth), False
        if kind == "child_page":
            return f"[{data.get('title', 'Untitled')}](https://www.notion.so/{nid(block['id'])})", False
        if kind == "child_database":
            return f"Database: {data.get('title', 'Untitled')}", False
        if kind in ("image", "file", "pdf", "video", "audio"):
            url = _file_url(data)
            label = rich_text(data.get("caption")) or data.get("name") or kind
            if not url:
                return label, False
            return (f"![{label}]({url})" if kind == "image" else f"[{label}]({url})"), False
        if kind in ("bookmark", "embed", "link_preview"):
            url = data.get("url", "")
            label = rich_text(data.get("caption")) or url
            return (f"[{label}]({url})" if url else ""), False
        return "", False  # table_of_contents, breadcrumb, unsupported...

    async def _render_inline(self, block: dict[str, Any], depth: int) -> str:
        """Containers without own content (columns): render children at the same level."""
        if not block.get("has_children"):
            return ""
        return await self._render(block["id"], depth)
