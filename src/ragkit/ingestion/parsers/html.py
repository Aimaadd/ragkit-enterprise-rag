"""HTML -> structured markdown (BeautifulSoup)."""

from __future__ import annotations

import re
from typing import Any

from ragkit.core.errors import optional_import
from ragkit.core.models import Block, BlockType, ParsedDocument
from ragkit.core.registry import register
from ragkit.ingestion.parsers._base import ThreadedParser
from ragkit.ingestion.parsers._markdown import build_parsed, detect_qa, make_table

_REMOVE = {"script", "style", "nav", "footer", "noscript", "iframe", "svg", "form", "template",
           "aside", "head", "button", "select", "canvas"}
_REMOVE_ROLES = {"navigation", "contentinfo", "banner", "search"}
_INLINE = {"a", "span", "strong", "b", "em", "i", "code", "small", "u", "sup", "sub", "label",
           "font", "mark", "abbr", "cite", "time", "q", "kbd", "s", "del", "ins", "bdi", "wbr"}
_PARA = {"p", "blockquote", "dt", "dd", "figcaption", "summary", "address", "caption"}
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _inline(node: Any) -> str:
    from bs4 import Comment, NavigableString, Tag

    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return _WS.sub(" ", str(node))
    if not isinstance(node, Tag) or node.name in _REMOVE:
        return ""
    inner = "".join(_inline(c) for c in node.children)
    stripped = inner.strip()
    if not stripped:
        return " " if inner else ""
    lead = " " if inner[:1].isspace() else ""
    trail = " " if inner[-1:].isspace() else ""
    name = node.name
    if name == "br":
        return " "
    if name in ("strong", "b"):
        return f"{lead}**{stripped}**{trail}"
    if name in ("em", "i"):
        return f"{lead}*{stripped}*{trail}"
    if name == "code":
        return f"{lead}`{stripped}`{trail}"
    if name == "a":
        href = str(node.get("href") or "")
        if href.startswith(("http://", "https://")):
            return f"{lead}[{stripped}]({href}){trail}"
    return inner


def _classes(tag: Any) -> str:
    value = tag.get("class")
    return " ".join(value) if isinstance(value, list) else str(value or "")


def _plain(node: Any) -> str:
    return _norm(node.get_text(" "))


def _list_lines(el: Any, depth: int = 0) -> list[str]:
    ordered = el.name == "ol"
    try:
        n = int(el.get("start", 1))
    except (TypeError, ValueError):
        n = 1
    lines: list[str] = []
    for li in el.find_all("li", recursive=False):
        nested = [c for c in li.children if getattr(c, "name", None) in ("ul", "ol")]
        text = _norm("".join(_inline(c) for c in li.children if c not in nested))
        marker = f"{n}." if ordered else "-"
        lines.append("  " * depth + f"{marker} {text}".rstrip())
        n += 1
        for sub in nested:
            lines.extend(_list_lines(sub, depth + 1))
    return lines


def _table_md(el: Any) -> str | None:
    rows: list[list[str]] = []
    for tr in el.find_all("tr"):
        if tr.find_parent("table") is not el:
            continue
        cells: list[str] = []
        for c in tr.find_all(["th", "td"], recursive=False):
            cells.append(_norm(_inline_children(c)))
            try:
                span = int(c.get("colspan", 1))
            except (TypeError, ValueError):
                span = 1
            cells.extend([""] * (max(span, 1) - 1))
        if any(cells):
            rows.append(cells)
    if not rows:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    return make_table(rows[0], rows[1:])


def _inline_children(el: Any) -> str:
    return "".join(_inline(c) for c in el.children)


class _Walker:
    def __init__(self, page: int | None) -> None:
        self.page = page
        self.blocks: list[Block] = []
        self._pending: list[str] = []

    def emit(self, btype: BlockType, text: str, level: int | None = None) -> None:
        if text.strip():
            self.blocks.append(Block(type=btype, text=text, level=level, page=self.page))

    def flush(self) -> None:
        text = _norm("".join(self._pending))
        self._pending = []
        self.emit(BlockType.PARAGRAPH, text)

    def walk(self, el: Any) -> None:
        from bs4 import Comment, NavigableString, Tag

        for child in el.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                self._pending.append(_WS.sub(" ", str(child)))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name in _REMOVE or str(child.get("role") or "") in _REMOVE_ROLES:
                continue
            if re.fullmatch(r"h[1-6]", name):
                self.flush()
                self.emit(BlockType.HEADING, _plain(child), int(name[1]))
            elif name in _PARA:
                self.flush()
                self.emit(BlockType.PARAGRAPH, _norm(_inline_children(child)))
            elif name in ("ul", "ol"):
                self.flush()
                self.emit(BlockType.LIST, "\n".join(_list_lines(child)))
            elif name == "table":
                self.flush()
                md = _table_md(child)
                if md:
                    self.emit(BlockType.TABLE, md)
            elif name == "pre":
                self.flush()
                code = child.find("code")
                classes = f"{_classes(child)} {_classes(code) if code else ''}"
                lang = next(iter(re.findall(r"language-(\w+)", classes)), "")
                self.emit(BlockType.CODE, f"```{lang}\n{child.get_text().strip(chr(10))}\n```")
            elif name == "img":
                self.flush()
                self.emit(BlockType.IMAGE, _norm(str(child.get("alt") or "")))
            elif name in ("hr",):
                self.flush()
            elif name == "br":
                self._pending.append(" ")
            elif name in _INLINE:
                self._pending.append(_inline(child))
            else:  # div, section, article, main, body, ul-less containers...
                self.flush()
                self.walk(child)
                self.flush()
        # caller flushes at container boundaries


def html_to_blocks(soup_root: Any, *, page: int | None = None) -> list[Block]:
    w = _Walker(page)
    w.walk(soup_root)
    w.flush()
    return detect_qa(w.blocks)


@register("parser", "html", "htm")
class HtmlParser(ThreadedParser):
    """Strips nav/script/style/footer and converts to structured markdown."""

    mime_types = ("text/html", "application/xhtml+xml")
    extensions = (".html", ".htm", ".xhtml")

    def parse_sync(self, content: bytes, mime_type: str, filename: str | None) -> ParsedDocument:
        bs4 = optional_import("bs4", "parsing")
        soup = bs4.BeautifulSoup(content, "html.parser")
        title_tag = soup.find("title")
        title = _plain(title_tag) if title_tag else ""
        if not title:
            h1 = soup.find("h1")
            title = _plain(h1) if h1 else ""
        html_tag = soup.find("html")
        lang = str(html_tag.get("lang") or "")[:2].lower() if html_tag else ""
        desc = soup.find("meta", attrs={"name": "description"})
        meta: dict[str, Any] = {}
        if desc and desc.get("content"):
            meta["description"] = _norm(str(desc["content"]))
        root = soup.find("main") or soup.find("article") or soup.find("body") or soup
        blocks = html_to_blocks(root)
        return build_parsed(blocks, title=title or None, language=lang or None, metadata=meta)
