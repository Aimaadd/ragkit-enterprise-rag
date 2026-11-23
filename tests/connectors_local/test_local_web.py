from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import pytest

from ragkit.connectors.web import WebConnector, normalize_url
from ragkit.core.errors import ConnectorError
from ragkit.core.models import EventKind

HOST = "https://docs.example.com"


def page(title: str, *links: str, head: str = "", lang: str = "fr") -> str:
    anchors = "".join(f'<a href="{href}">link</a>' for href in links)
    return (
        f'<html lang="{lang}-FR"><head><title>{title}</title>{head}</head>'
        f"<body><h1>{title}</h1>{anchors}</body></html>"
    )


@dataclass
class Site:
    """Tiny fake web server: path -> (status, headers, body)."""

    routes: dict[str, tuple[int, dict[str, str], bytes | str]] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)

    def add(
        self,
        path: str,
        body: bytes | str = "",
        status: int = 200,
        content_type: str | None = "text/html; charset=utf-8",
        **headers: str,
    ) -> None:
        h = dict(headers)
        if content_type:
            h["content-type"] = content_type
        self.routes[path] = (status, h, body)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        key = request.url.path + (f"?{request.url.query.decode()}" if request.url.query else "")
        if request.url.host != "docs.example.com" and key not in self.routes:
            return httpx.Response(200, text=page("External"), headers={"content-type": "text/html"})
        status, headers, body = self.routes.get(key, (404, {}, "not found"))
        content = body if isinstance(body, bytes) else body.encode()
        return httpx.Response(status, headers=headers, content=content)

    def paths(self, method: str = "GET") -> list[str]:
        return [r.url.path for r in self.requests if r.method == method]


@pytest.fixture
def site() -> Site:
    return Site()


@pytest.fixture
def make(make_config, site: Site) -> Callable[..., WebConnector]:
    def factory(**options) -> WebConnector:
        options.setdefault("start_urls", [f"{HOST}/"])
        options.setdefault("rate_limit_per_sec", 1000)
        options.setdefault("retry_backoff", 0)
        options.setdefault("max_retries", 1)
        config = make_config("web", options=options, metadata={"site": "docs"})
        return WebConnector(config, transport=httpx.MockTransport(site.handler))

    return factory


def test_normalize_url() -> None:
    assert normalize_url("HTTPS://Docs.Example.com:443/a#frag") == "https://docs.example.com/a"
    assert normalize_url("https://x.com") == "https://x.com/"
    assert normalize_url("mailto:a@b.c") is None
    assert normalize_url("/relative") is None


async def test_crawl_extracts_documents_and_links(make, collect, site: Site) -> None:
    site.add("/", page("Accueil", "/a", "b", "https://other.com/x", "mailto:x@y.z", "#top"))
    site.add("/a", page("Page A", "/", "/doc.pdf"))
    site.add("/b", page("Page B"))
    site.add("/doc.pdf", b"%PDF-1.4", content_type="application/pdf")
    connector = make()
    events = await collect(connector)
    upserts = events[EventKind.UPSERT]
    assert set(upserts) == {f"{HOST}/", f"{HOST}/a", f"{HOST}/b", f"{HOST}/doc.pdf"}
    home = upserts[f"{HOST}/"].document
    assert home.title == "Accueil"
    assert home.mime_type == "text/html"
    assert home.language == "fr"
    assert home.url == f"{HOST}/"
    assert home.content.startswith(b"<html")
    assert home.metadata["site"] == "docs"
    assert home.version == home.content_hash()[:16]
    pdf = upserts[f"{HOST}/doc.pdf"].document
    assert pdf.mime_type == "application/pdf"
    assert pdf.content == b"%PDF-1.4"
    assert pdf.filename == "doc.pdf"
    assert "/robots.txt" in site.paths()
    assert all(r.headers["user-agent"] == "ragkit-bot/1.0" for r in site.requests)
    assert not WebConnector.emits_deletes


async def test_max_depth_and_max_pages(make, collect, site: Site) -> None:
    site.add("/", page("0", "/1"))
    site.add("/1", page("1", "/2"))
    site.add("/2", page("2", "/3"))
    site.add("/3", page("3"))
    events = await collect(make(max_depth=1))
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/", f"{HOST}/1"}
    events = await collect(make(max_pages=3))
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/", f"{HOST}/1", f"{HOST}/2"}


async def test_allowed_domains_include_exclude(make, collect, site: Site) -> None:
    site.add("/", page("Home", "/docs/a", "/docs/skip/b", "/blog/c", "https://other.com/d"))
    site.add("/docs/a", page("A"))
    site.add("/docs/skip/b", page("B"))
    site.add("/blog/c", page("C"))
    events = await collect(make(include=[r"/docs/"], exclude=[r"/skip/"]))
    # start url is exempt from include
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/", f"{HOST}/docs/a"}
    assert not any(r.url.host == "other.com" for r in site.requests)


async def test_subdomain_allowed(make, collect, site: Site) -> None:
    site.add("/", page("Home", "https://kb.docs.example.com/x"))
    site.add("/x", page("X"))
    events = await collect(make(allowed_domains=["docs.example.com"]))
    assert "https://kb.docs.example.com/x" in events[EventKind.UPSERT]


async def test_robots_txt_respected(make, collect, site: Site) -> None:
    site.add("/robots.txt", "User-agent: *\nDisallow: /private\n", content_type="text/plain")
    site.add("/", page("Home", "/private/x", "/public"))
    site.add("/private/x", page("Secret"))
    site.add("/public", page("Public"))
    events = await collect(make())
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/", f"{HOST}/public"}
    assert "/private/x" not in site.paths()
    site.requests.clear()
    events = await collect(make(respect_robots=False))
    assert f"{HOST}/private/x" in events[EventKind.UPSERT]
    assert "/robots.txt" not in site.paths()


async def test_robots_forbidden_blocks_everything(make, collect, site: Site) -> None:
    site.add("/robots.txt", "nope", status=403)
    site.add("/", page("Home"))
    events = await collect(make())
    assert not events[EventKind.UPSERT]


async def test_sitemaps_including_index(make, collect, site: Site) -> None:
    site.add(
        "/sitemap.xml",
        f"<sitemapindex><sitemap><loc>{HOST}/sm1.xml</loc></sitemap></sitemapindex>",
        content_type="application/xml",
    )
    site.add(
        "/sm1.xml",
        f"<urlset><url><loc>{HOST}/p1</loc></url>"
        f"<url><loc><![CDATA[{HOST}/p2?x=1&amp;y=2]]></loc></url></urlset>",
        content_type="application/xml",
    )
    site.add("/p1", page("P1"))
    site.add("/p2?x=1&y=2", page("P2"))
    events = await collect(make(start_urls=[], sitemap_urls=[f"{HOST}/sitemap.xml"]))
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/p1", f"{HOST}/p2?x=1&y=2"}


async def test_conditional_requests_yield_seen(make, collect, site: Site) -> None:
    site.add("/", page("Home", "/a"), etag='"v1"')
    site.add("/a", page("A"), etag='"a1"', **{"last-modified": "Wed, 01 Jan 2025 10:00:00 GMT"})
    connector = make()
    first = await collect(connector)
    assert first[EventKind.UPSERT][f"{HOST}/"].document.version == '"v1"'
    assert first[EventKind.UPSERT][f"{HOST}/a"].document.source_updated_at.year == 2025
    cursor = connector.next_cursor()

    site.requests.clear()
    original = site.handler

    def revalidating(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/", "/a") and (
            request.headers.get("if-none-match") or request.headers.get("if-modified-since")
        ):
            site.requests.append(request)
            return httpx.Response(304)
        return original(request)

    connector._transport = httpx.MockTransport(revalidating)
    second = await collect(connector, cursor)
    assert not second[EventKind.UPSERT]
    # child page /a is still reached through links stored in the cursor
    assert set(second[EventKind.SEEN]) == {f"{HOST}/", f"{HOST}/a"}
    conditional = {r.url.path: r for r in site.requests}
    assert conditional["/"].headers["if-none-match"] == '"v1"'
    assert conditional["/a"].headers["if-modified-since"] == "Wed, 01 Jan 2025 10:00:00 GMT"
    assert connector.next_cursor() is not None


async def test_changed_page_after_conditional_request(make, collect, site: Site) -> None:
    site.add("/", page("Home"), etag='"v1"')
    connector = make()
    await collect(connector)
    cursor = connector.next_cursor()
    site.add("/", page("Home v2"), etag='"v2"')
    events = await collect(connector, cursor)
    assert events[EventKind.UPSERT][f"{HOST}/"].document.title == "Home v2"
    assert events[EventKind.UPSERT][f"{HOST}/"].document.version == '"v2"'


async def test_unchanged_content_without_validators_is_seen(make, collect, site: Site) -> None:
    site.add("/", page("Home", "/a"))
    site.add("/a", page("A"))
    connector = make()
    await collect(connector)
    cursor = connector.next_cursor()
    events = await collect(connector, cursor)
    assert not events[EventKind.UPSERT]
    assert set(events[EventKind.SEEN]) == {f"{HOST}/", f"{HOST}/a"}
    site.add("/a", page("A changed"))
    events = await collect(connector, cursor)
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/a"}


async def test_gone_pages_are_not_reported(make, collect, site: Site) -> None:
    site.add("/", page("Home", "/a"))
    site.add("/a", page("A"))
    connector = make()
    await collect(connector)
    cursor = connector.next_cursor()
    del site.routes["/a"]
    events = await collect(connector, cursor)
    assert f"{HOST}/a" not in events[EventKind.SEEN] | events[EventKind.UPSERT]


async def test_server_errors_keep_previous_pages(make, collect, site: Site) -> None:
    site.add("/", page("Home", "/a", "/b"))
    site.add("/a", page("A"))
    site.add("/b", page("B"))
    connector = make()
    await collect(connector)
    cursor = connector.next_cursor()
    site.add("/a", "oops", status=500)
    events = await collect(connector, cursor)
    assert f"{HOST}/a" in events[EventKind.SEEN]  # known page + transient failure => SEEN
    assert f"{HOST}/b" in events[EventKind.SEEN]

    # a never-seen page that fails is just skipped
    fresh = make()
    site.add("/", page("Home", "/a", "/b"))
    events = await collect(fresh)
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/", f"{HOST}/b"}


async def test_retry_after_on_429(make, collect, site: Site) -> None:
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, text=page("Home"), headers={"content-type": "text/html"})

    connector = make()
    connector._transport = httpx.MockTransport(flaky)
    events = await collect(connector)
    assert f"{HOST}/" in events[EventKind.UPSERT]
    assert calls["n"] == 2


async def test_noindex_and_nofollow(make, collect, site: Site) -> None:
    site.add(
        "/",
        page("Home", "/a", "/hidden", head='<meta name="robots" content="noindex">'),
    )
    site.add("/a", page("A"))
    site.add("/hidden", page("H"))
    events = await collect(make())
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/a", f"{HOST}/hidden"}  # noindex: followed

    site.add("/", page("Home", "/a", head='<meta name="robots" content="nofollow">'))
    events = await collect(make())
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/"}


async def test_non_document_and_static_assets_skipped(make, collect, site: Site) -> None:
    site.add("/", page("Home", "/logo.png", "/api/data", "/doc.docx"))
    site.add("/api/data", b"{}", content_type="application/json")
    site.add(
        "/doc.docx",
        b"PK",
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    events = await collect(make())
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/", f"{HOST}/doc.docx"}
    assert "/logo.png" not in site.paths()


async def test_redirect_outside_domain_is_dropped(make, collect, site: Site) -> None:
    site.add("/", page("Home", "/go"))
    site.add("/go", "", status=302, location="https://elsewhere.org/landing")
    events = await collect(make())
    assert set(events[EventKind.UPSERT]) == {f"{HOST}/"}


async def test_healthcheck(make, site: Site) -> None:
    site.add("/", "ok")
    assert await make().healthcheck()
    site.add("/", "down", status=503)
    assert not await make(max_retries=0).healthcheck()


def test_option_validation(make_config) -> None:
    with pytest.raises(ConnectorError, match="start_urls"):
        WebConnector(make_config("web", options={}))
    with pytest.raises(ConnectorError, match="http"):
        WebConnector(make_config("web", options={"start_urls": ["ftp://x"]}))
    with pytest.raises(ConnectorError, match="regex"):
        WebConnector(
            make_config("web", options={"start_urls": ["https://x.com"], "include": ["("]})
        )
    with pytest.raises(ConnectorError, match="max_pages"):
        WebConnector(make_config("web", options={"start_urls": ["https://x.com"], "max_pages": 0}))
