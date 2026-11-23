"""Tiny helpers to render ticket/chat/article content as structure-aware markdown.

Documents are rendered as ``# KEY Title`` + a key/value metadata table + ``##`` sections so the
structured chunker can split on headings and keep tables whole.
"""

from __future__ import annotations

import html as html_lib
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

_markdownify: Any
try:  # optional: ``ragkit[parsing]``
    import markdownify as _markdownify
except ImportError:  # pragma: no cover - depends on environment
    _markdownify = None

# --------------------------------------------------------------------------- dates


def parse_datetime(value: Any) -> datetime | None:
    """ISO-8601 string / epoch seconds (or ms) / datetime -> aware UTC datetime (None on junk)."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)) or (isinstance(value, str) and _is_number(value)):
        num = float(value)
        dt = datetime.fromtimestamp(num / 1000 if num > 1e11 else num, UTC)
    else:
        try:
            dt = datetime.fromisoformat(str(value).strip().replace(" ", "T", 1))
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


# --------------------------------------------------------------------------- building blocks


def clean_cell(value: Any) -> str:
    """Single-line, pipe-safe text for a markdown table cell."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        value = ", ".join(str(v) for v in value if v not in (None, ""))
    text = re.sub(r"\s*\n\s*", " ", str(value)).strip()
    return text.replace("|", "\\|")


def md_table(
    rows: Iterable[tuple[str, Any]] | Mapping[str, Any],
    headers: tuple[str, str] = ("Champ", "Valeur"),
) -> str:
    """Two-column key/value table; rows with an empty value are skipped. '' if nothing left."""
    items = rows.items() if isinstance(rows, Mapping) else rows
    body = [(k, clean_cell(v)) for k, v in items]
    body = [(k, v) for k, v in body if v]
    if not body:
        return ""
    lines = [f"| {headers[0]} | {headers[1]} |", "| --- | --- |"]
    lines += [f"| {clean_cell(k)} | {v} |" for k, v in body]
    return "\n".join(lines)


class MarkdownDoc:
    """Accumulates ``# title``, tables and ``##`` sections; empty parts are dropped."""

    def __init__(self, title: str, level: int = 1):
        self._parts: list[str] = [f"{'#' * level} {clean_cell(title) or 'Sans titre'}"]

    def add(self, text: str | None) -> MarkdownDoc:
        if text and text.strip():
            self._parts.append(text.strip())
        return self

    def table(
        self, rows: Iterable[tuple[str, Any]] | Mapping[str, Any], **kw: Any
    ) -> MarkdownDoc:
        return self.add(md_table(rows, **kw))

    def section(self, title: str, body: str | None, level: int = 2) -> MarkdownDoc:
        if body and body.strip():
            self._parts.append(f"{'#' * level} {title}\n\n{body.strip()}")
        return self

    def render(self) -> str:
        return "\n\n".join(self._parts) + "\n"

    def encode(self) -> bytes:
        return self.render().encode("utf-8")


# --------------------------------------------------------------------------- headings

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_ATX_RE = re.compile(r"^(#{1,6})(\s+.*)$")


def shift_headings(markdown: str, offset: int) -> str:
    """Demote ATX headings by ``offset`` levels (max ``######``), skipping code fences."""
    if offset <= 0:
        return markdown
    out: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence and (m := _ATX_RE.match(line)):
            line = "#" * min(6, len(m.group(1)) + offset) + m.group(2)
        out.append(line)
    return "\n".join(out)


def _collapse_blank_lines(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --------------------------------------------------------------------------- HTML


_TAG_RE = re.compile(r"<[^>]+>")
_BLOCK_TAG_RE = re.compile(r"</?(?:p|div|br|li|tr|h[1-6]|ul|ol|table)\b[^>]*>", re.I)


def html_to_markdown(html: str | None, heading_offset: int = 0) -> str:
    """HTML -> markdown (markdownify when installed, else a plain-text fallback)."""
    if not html or not html.strip():
        return ""
    if _markdownify is not None:
        text = _markdownify.markdownify(
            html, heading_style="ATX", bullets="-", strip=["script", "style"]
        )
    else:  # pragma: no cover - depends on environment
        text = html_lib.unescape(_TAG_RE.sub("", _BLOCK_TAG_RE.sub("\n", html)))
    return shift_headings(_collapse_blank_lines(text), heading_offset)


# --------------------------------------------------------------------------- Jira wiki text


def wiki_to_markdown(text: str | None, heading_offset: int = 0) -> str:
    """Light Jira wiki markup -> markdown: headings and {code}/{noformat} blocks only.

    Everything else (lists ``*``/``#``, links, bold) is kept as readable text.
    """
    if not text:
        return ""
    text = re.sub(
        r"\{(?:code|noformat)(?::[^}]*)?\}\s*(.*?)\s*\{(?:code|noformat)\}",
        lambda m: f"\n```\n{m.group(1)}\n```\n",
        text.replace("\r\n", "\n"),
        flags=re.S,
    )
    text = re.sub(
        r"^h([1-6])\.\s+(.*)$",
        lambda m: f"{'#' * min(6, int(m.group(1)) + heading_offset)} {m.group(2)}",
        text,
        flags=re.M,
    )
    return _collapse_blank_lines(text)


# --------------------------------------------------------------------------- ADF


def adf_to_markdown(node: Any, heading_offset: int = 0) -> str:
    """Atlassian Document Format (Jira Cloud v3, Confluence) -> markdown."""
    if not node:
        return ""
    if isinstance(node, str):
        return node
    return _collapse_blank_lines(_Adf(heading_offset).block(node))


class _Adf:
    def __init__(self, heading_offset: int):
        self.offset = heading_offset

    # -- blocks
    def block(self, node: dict[str, Any]) -> str:
        kind = node.get("type")
        content = node.get("content") or []
        attrs = node.get("attrs") or {}
        if kind == "doc":
            return self.blocks(content)
        if kind == "paragraph":
            return self.inline(content)
        if kind == "heading":
            level = min(6, int(attrs.get("level", 1)) + self.offset)
            return f"{'#' * level} {self.inline(content)}"
        if kind in ("bulletList", "orderedList", "taskList", "decisionList"):
            return self.list_(node, 0)
        if kind == "codeBlock":
            code = "".join(c.get("text", "") for c in content)
            return f"```{attrs.get('language') or ''}\n{code}\n```"
        if kind == "blockquote":
            return self.quote(self.blocks(content))
        if kind == "panel":
            label = str(attrs.get("panelType", "note")).capitalize()
            return self.quote(f"**{label}**\n\n{self.blocks(content)}")
        if kind == "rule":
            return "---"
        if kind in ("expand", "nestedExpand"):
            title = attrs.get("title")
            body = self.blocks(content)
            return f"**{title}**\n\n{body}" if title else body
        if kind == "table":
            return self.table(content)
        if kind in ("mediaSingle", "mediaGroup", "media"):
            return self.media(node)
        return self.blocks(content) if content else self.inline([node])

    def blocks(self, nodes: Sequence[dict[str, Any]]) -> str:
        parts = [p for n in nodes if (p := self.block(n)).strip()]
        return "\n\n".join(parts)

    def quote(self, text: str) -> str:
        return "\n".join(f"> {line}".rstrip() for line in text.splitlines())

    def media(self, node: dict[str, Any]) -> str:
        if node.get("type") == "media":
            alt = (node.get("attrs") or {}).get("alt")
            return f"[image: {alt}]" if alt else ""
        return "\n".join(m for c in node.get("content") or [] if (m := self.media(c)))

    # -- lists
    def list_(self, node: dict[str, Any], depth: int) -> str:
        kind = node.get("type")
        lines: list[str] = []
        for i, item in enumerate(node.get("content") or [], start=1):
            if kind == "orderedList":
                start = int((node.get("attrs") or {}).get("order", 1))
                marker = f"{start + i - 1}."
            elif kind == "taskList":
                done = (item.get("attrs") or {}).get("state") == "DONE"
                marker = "- [x]" if done else "- [ ]"
            else:
                marker = "-"
            pad = "  " * depth
            first = True
            children = item.get("content") or []
            if item.get("type") in ("taskItem", "decisionItem"):  # inline content
                lines.append(f"{pad}{marker} {self.inline(children)}".rstrip())
                continue
            for child in children:
                ctype = child.get("type")
                if ctype in ("bulletList", "orderedList", "taskList"):
                    lines.append(self.list_(child, depth + 1))
                    continue
                if ctype == "paragraph":
                    text = self.inline(child.get("content") or [])
                else:
                    text = self.block(child)
                if first:
                    lines.append(f"{pad}{marker} {text}".rstrip())
                    first = False
                else:
                    lines.append("\n".join(f"{pad}  {ln}" for ln in text.splitlines()))
        return "\n".join(lines)

    # -- tables
    def table(self, rows: Sequence[dict[str, Any]]) -> str:
        grid: list[list[str]] = []
        header = False
        for r_index, row in enumerate(rows):
            cells = row.get("content") or []
            if r_index == 0 and cells and cells[0].get("type") == "tableHeader":
                header = True
            grid.append(
                [
                    clean_cell(self.blocks(c.get("content") or []).replace("\n\n", " "))
                    for c in cells
                ]
            )
        if not grid:
            return ""
        width = max(len(r) for r in grid)
        grid = [r + [""] * (width - len(r)) for r in grid]
        head, body = (grid[0], grid[1:]) if header else ([""] * width, grid)
        lines = [f"| {' | '.join(head)} |", f"|{' --- |' * width}"]
        lines += [f"| {' | '.join(r)} |" for r in body]
        return "\n".join(lines)

    # -- inline
    def inline(self, nodes: Sequence[dict[str, Any]]) -> str:
        return "".join(self.inline_node(n) for n in nodes)

    def inline_node(self, node: dict[str, Any]) -> str:
        kind = node.get("type")
        attrs = node.get("attrs") or {}
        if kind == "text":
            return self.marks(node.get("text", ""), node.get("marks") or [])
        if kind == "hardBreak":
            return "  \n"
        if kind == "mention":
            return str(attrs.get("text") or f"@{attrs.get('id', 'user')}")
        if kind == "emoji":
            return str(attrs.get("text") or attrs.get("shortName") or "")
        if kind in ("inlineCard", "blockCard", "embedCard"):
            return str(attrs.get("url") or "")
        if kind == "status":
            return f"[{attrs.get('text', '')}]"
        if kind == "date":
            ts = parse_datetime(attrs.get("timestamp"))
            return ts.date().isoformat() if ts else ""
        if kind in ("media", "mediaInline"):
            return self.media(node)
        if node.get("content"):
            return self.inline(node["content"])
        return str(node.get("text") or "")

    @staticmethod
    def marks(text: str, marks: Sequence[dict[str, Any]]) -> str:
        if not text.strip():
            return text
        lead, core, trail = re.match(r"(\s*)(.*?)(\s*)\Z", text, re.S).groups()  # type: ignore[union-attr]
        types = {m.get("type"): m for m in marks}
        if "code" in types:
            core = f"`{core}`"
        if "strong" in types:
            core = f"**{core}**"
        if "em" in types:
            core = f"*{core}*"
        if "strike" in types:
            core = f"~~{core}~~"
        if "link" in types:
            core = f"[{core}]({(types['link'].get('attrs') or {}).get('href', '')})"
        return f"{lead}{core}{trail}"
