"""Polite web crawler (robots.txt, sitemaps, conditional requests, rate limit)."""

from __future__ import annotations

import asyncio
import gzip
import html
import posixpath
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import unquote, urldefrag, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ragkit.connectors._common import (
    LocalConnector,
    decode_json_cursor,
    encode_json_cursor,
    guess_mime,
    humanize,
    parse_options,
    sha_prefix,
)
from ragkit.connectors._http import HttpClient
from ragkit.core.config import ConnectorConfig
from ragkit.core.errors import ConnectorError, optional_import
from ragkit.core.models import ConnectorEvent, SourceDocument
from ragkit.core.observability import get_logger
from ragkit.core.registry import register

log = get_logger(__name__)

HTML_MIMES = {"text/html", "application/xhtml+xml"}
DOCUMENT_MIMES = HTML_MIMES | {
    "application/pdf",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/plain",
    "text/markdown",
    "text/csv",
}
SKIPPED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".bmp", ".css", ".js", ".mjs",
    ".json", ".xml", ".rss", ".atom", ".woff", ".woff2", ".ttf", ".eot", ".zip", ".gz", ".tar",
    ".tgz", ".rar", ".7z", ".mp3", ".mp4", ".avi", ".mov", ".wav", ".webm", ".exe", ".dmg",
    ".iso", ".bin",
}  # fmt: skip
MAX_SITEMAPS = 50


class WebOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_urls: list[str] = Field(default_factory=list)
    sitemap_urls: list[str] = Field(default_factory=list)
    allowed_domains: list[str] = Field(default_factory=list)
    include: list[str] = Field(default_factory=list)  # regexes (re.search) on the URL
    exclude: list[str] = Field(default_factory=list)
    max_pages: int = Field(500, ge=1)
    max_depth: int = Field(3, ge=0)
    respect_robots: bool = True
    user_agent: str = "ragkit-bot/1.0"
    concurrency: int = Field(4, ge=1)
    rate_limit_per_sec: float | None = Field(2.0, gt=0)
    timeout: float = Field(30.0, gt=0)
    max_retries: int = Field(3, ge=0)
    retry_backoff: float = Field(0.5, ge=0)
    max_file_mb: float = 50

    @field_validator("start_urls", "sitemap_urls")
    @classmethod
    def _http_urls(cls, urls: list[str]) -> list[str]:
        for url in urls:
            if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).netloc:
                raise ValueError(f"not an absolute http(s) URL: {url!r}")
        return urls

    @field_validator("include", "exclude")
    @classmethod
    def _regexes(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
        return patterns

    @model_validator(mode="after")
    def _need_seeds(self) -> WebOptions:
        if not self.start_urls and not self.sitemap_urls:
            raise ValueError("at least one of start_urls / sitemap_urls is required")
        return self


def normalize_url(url: str) -> str | None:
    """Absolute http(s) URL without fragment, lowercase scheme/host; None if unusable."""
    url, _ = urldefrag(url.strip())
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    netloc = parts.netloc.lower()
    for scheme, port in (("http", ":80"), ("https", ":443")):
        if parts.scheme.lower() == scheme and netloc.endswith(port):
            netloc = netloc[: -len(port)]
    return urlunsplit((parts.scheme.lower(), netloc, parts.path or "/", parts.query, ""))


class _Robots:
    """robots.txt cache per origin; 401/403 => disallow all, other failures => allow all."""

    def __init__(self, client: HttpClient, user_agent: str):
        self._client = client
        self._ua = user_agent
        self._parsers: dict[str, RobotFileParser] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        async with self._locks.setdefault(origin, asyncio.Lock()):
            if origin not in self._parsers:
                self._parsers[origin] = await self._load(origin)
        return self._parsers[origin].can_fetch(self._ua, url)

    async def _load(self, origin: str) -> RobotFileParser:
        parser = RobotFileParser()
        try:
            resp = await self._client.get(f"{origin}/robots.txt")
        except ConnectorError:
            parser.allow_all = True
            return parser
        if resp.status_code in (401, 403):
            parser.disallow_all = True
        elif resp.is_success:
            parser.parse(resp.text.splitlines())
        else:
            parser.allow_all = True
        return parser


@dataclass
class _Result:
    url: str
    event: ConnectorEvent | None = None
    entry: dict[str, Any] | None = None
    links: list[str] = field(default_factory=list)


@register("connector", "web")
class WebConnector(LocalConnector):
    """Breadth-first crawler. Conditional requests (ETag/Last-Modified) and content hashes
    are kept in the cursor so unchanged pages yield SEEN.

    Pages not reached (404, beyond max_pages/max_depth, robots) are not reported, so the
    pipeline deletes them. Transient failures (5xx, network) on previously seen pages yield
    SEEN to avoid false deletions.
    """

    source_system = "web"
    emits_deletes = False

    def __init__(self, config: ConnectorConfig, *, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__(config)
        self.options = parse_options(WebOptions, config)
        self._transport = transport
        domains = {d.lower().lstrip("*.") for d in self.options.allowed_domains}
        if not domains:
            seeds = self.options.start_urls or self.options.sitemap_urls
            domains = {urlsplit(u).hostname.lower() for u in seeds if urlsplit(u).hostname}
        self._domains = domains
        self._include = [re.compile(p) for p in self.options.include]
        self._exclude = [re.compile(p) for p in self.options.exclude]

    def _client(self) -> HttpClient:
        o = self.options
        return HttpClient(
            headers={"User-Agent": o.user_agent},
            timeout=o.timeout,
            max_retries=o.max_retries,
            backoff_base=o.retry_backoff,
            rate_limit_per_sec=o.rate_limit_per_sec,
            transport=self._transport,
        )

    # ------------------------------------------------------------------ URL policy

    def _domain_ok(self, url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        return any(host == d or host.endswith(f".{d}") for d in self._domains)

    def _url_ok(self, url: str, *, seed: bool = False) -> bool:
        if not self._domain_ok(url):
            return False
        if posixpath.splitext(urlsplit(url).path.lower())[1] in SKIPPED_EXTENSIONS:
            return False
        if any(rx.search(url) for rx in self._exclude):
            return False
        return seed or not self._include or any(rx.search(url) for rx in self._include)

    # ------------------------------------------------------------------ sitemaps

    async def _sitemap_urls(self, client: HttpClient) -> list[str]:
        queue = [u for u in (normalize_url(u) for u in self.options.sitemap_urls) if u]
        seen_maps: set[str] = set()
        urls: list[str] = []
        while queue and len(seen_maps) < MAX_SITEMAPS:
            sitemap = queue.pop(0)
            if sitemap in seen_maps:
                continue
            seen_maps.add(sitemap)
            try:
                resp = await client.get(sitemap)
                if not resp.is_success:
                    log.warning("Sitemap %s returned HTTP %s", sitemap, resp.status_code)
                    continue
                data = resp.content
                if sitemap.endswith(".gz") or data[:2] == b"\x1f\x8b":
                    data = gzip.decompress(data)
                text = data.decode("utf-8", errors="replace")
            except Exception as exc:
                log.warning("Cannot read sitemap %s: %s", sitemap, exc)
                continue
            # regex instead of an XML parser: sitemaps are untrusted input
            locs = [
                html.unescape(re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", m, flags=re.S)).strip()
                for m in re.findall(r"<loc>\s*(.*?)\s*</loc>", text, flags=re.S | re.I)
            ]
            if re.search(r"<sitemapindex", text, flags=re.I):
                queue.extend(u for u in (normalize_url(loc) for loc in locs) if u)
            else:
                urls.extend(u for u in (normalize_url(loc) for loc in locs) if u)
        return urls

    # ------------------------------------------------------------------ page processing

    def _extract_html(self, content: bytes, base_url: str) -> tuple[str | None, str | None, list[str], bool]:
        """Returns (title, language, links, indexable)."""
        bs4 = optional_import("bs4", "parsing")
        soup = bs4.BeautifulSoup(content, "html.parser")
        title = None
        if soup.title and soup.title.get_text(strip=True):
            title = soup.title.get_text(strip=True)
        elif (h1 := soup.find("h1")) and h1.get_text(strip=True):
            title = h1.get_text(strip=True)
        lang = None
        if soup.html and soup.html.get("lang"):
            lang = str(soup.html["lang"]).split("-")[0].lower() or None
        robots = ""
        for meta in soup.find_all("meta", attrs={"name": re.compile("^robots$", re.I)}):
            robots += f" {meta.get('content', '')}".lower()
        indexable = "noindex" not in robots
        links: list[str] = []
        if "nofollow" not in robots:
            base = base_url
            if soup.base and soup.base.get("href"):
                base = urljoin(base_url, str(soup.base["href"]))
            for a in soup.find_all("a", href=True):
                if (rel := a.get("rel")) and "nofollow" in [str(r).lower() for r in rel]:
                    continue
                href = str(a["href"]).strip()
                if href.lower().startswith(("mailto:", "tel:", "javascript:")):
                    continue
                normalized = normalize_url(urljoin(base, href))
                if normalized:
                    links.append(normalized)
        return title, lang, list(dict.fromkeys(links)), indexable

    async def _process(
        self,
        client: HttpClient,
        robots: _Robots | None,
        url: str,
        prev: dict[str, Any] | None,
    ) -> _Result:
        result = _Result(url)
        if robots is not None and not await robots.allowed(url):
            log.info("Blocked by robots.txt: %s", url)
            return result
        headers: dict[str, str] = {}
        if prev:
            if prev.get("etag"):
                headers["If-None-Match"] = prev["etag"]
            if prev.get("last_modified"):
                headers["If-Modified-Since"] = prev["last_modified"]

        def keep_previous(reason: str) -> _Result:
            if prev:
                log.warning("%s for %s, keeping previous version", reason, url)
                result.event, result.entry = self._seen(url), prev
                result.links = list(prev.get("links", []))
            else:
                log.warning("%s for %s, skipped", reason, url)
            return result

        try:
            resp = await client.get(url, headers=headers)
        except ConnectorError as exc:
            return keep_previous(str(exc))
        if resp.status_code == 304 and prev:
            result.event, result.entry = self._seen(url), prev
            result.links = list(prev.get("links", []))
            return result
        if resp.status_code in (404, 410):
            return result
        if not resp.is_success:
            return keep_previous(f"HTTP {resp.status_code}")

        final_url = normalize_url(str(resp.url)) or url
        if not self._domain_ok(final_url):
            log.info("Redirected outside allowed domains: %s -> %s", url, final_url)
            return result
        content = resp.content
        if len(content) > self.options.max_file_mb * 1024 * 1024:
            log.warning("Skipping %s: larger than max_file_mb", url)
            return result
        mime = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if not mime or mime == "application/octet-stream":
            mime = guess_mime(urlsplit(final_url).path, default="")
        if mime not in DOCUMENT_MIMES:
            log.debug("Skipping %s: unsupported content type %r", url, mime)
            return result

        title: str | None = None
        language: str | None = None
        indexable = True
        if mime in HTML_MIMES:
            try:
                title, language, result.links, indexable = self._extract_html(content, final_url)
            except Exception as exc:
                log.error("Cannot parse HTML of %s: %s", url, exc)
        digest = sha_prefix(content)
        entry = {
            "etag": resp.headers.get("etag"),
            "last_modified": resp.headers.get("last-modified"),
            "hash": digest,
            "links": result.links,
        }
        result.entry = entry
        if not indexable:
            return result
        if prev and prev.get("hash") == digest:  # server without conditional requests
            result.event = self._seen(url)
            return result
        filename = posixpath.basename(unquote(urlsplit(final_url).path)) or None
        updated: datetime | None = None
        if lm := resp.headers.get("last-modified"):
            try:
                updated = parsedate_to_datetime(lm)
            except (TypeError, ValueError):
                updated = None
        document = SourceDocument(
            source_system=self.source_system,
            source_id=url,
            title=title or humanize(posixpath.splitext(filename or "")[0]) or url,
            content=content,
            mime_type="text/html" if mime in HTML_MIMES else mime,
            filename=filename,
            url=final_url,
            version=resp.headers.get("etag") or digest,
            language=language,
            source_updated_at=updated,
            metadata=self._merge_metadata({"url": final_url}),
        )
        result.event = self._upsert(document)
        return result

    # ------------------------------------------------------------------ connector API

    async def sync(self, cursor: str | None = None) -> AsyncIterator[ConnectorEvent]:
        opts = self.options
        previous: dict[str, Any] = decode_json_cursor(cursor).get("pages") or {}
        pages: dict[str, dict[str, Any]] = {}
        client = self._client()
        sem = asyncio.Semaphore(opts.concurrency)
        try:
            robots = _Robots(client, opts.user_agent) if opts.respect_robots else None
            frontier: dict[str, int] = {}
            for url in (normalize_url(u) for u in opts.start_urls):
                if url and self._url_ok(url, seed=True):
                    frontier[url] = 0
            for url in await self._sitemap_urls(client):
                if self._url_ok(url):
                    frontier.setdefault(url, 0)
            queued = set(frontier)
            fetched = 0

            async def bounded(url: str) -> _Result:
                async with sem:
                    try:
                        return await self._process(client, robots, url, previous.get(url))
                    except Exception as exc:  # one bad page never aborts the crawl
                        log.error("Error while crawling %s: %s", url, exc)
                        return _Result(url)

            while frontier and fetched < opts.max_pages:
                batch = list(frontier.items())[: opts.max_pages - fetched]
                frontier = {}
                fetched += len(batch)
                results = await asyncio.gather(*(bounded(u) for u, _ in batch))
                for (url, depth), res in zip(batch, results, strict=True):
                    if res.event is not None:
                        yield res.event
                    if res.entry is not None and res.event is not None:
                        pages[url] = res.entry
                    if depth >= opts.max_depth:
                        continue
                    for link in res.links:
                        if link not in queued and self._url_ok(link):
                            queued.add(link)
                            frontier[link] = depth + 1
        finally:
            await client.aclose()
        self._next_cursor = encode_json_cursor({"v": 1, "pages": pages})

    async def healthcheck(self) -> bool:
        client = self._client()
        try:
            seed = (self.options.start_urls or self.options.sitemap_urls)[0]
            resp = await client.request("HEAD", seed)
            return resp.status_code < 500
        except Exception:
            return False
        finally:
            await client.aclose()
