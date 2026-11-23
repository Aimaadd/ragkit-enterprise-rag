import base64

import httpx
import pytest

from ragkit.connectors.zendesk import ZendeskConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import DocumentStatus
from ragkit.core.registry import resolve

HC = "/api/v2/help_center"
HOST = "https://acme.zendesk.com"


def article(aid, title, updated, **extra):
    return {
        "id": aid, "title": title, "locale": "fr", "section_id": 11, "draft": False, "outdated": False,
        "label_names": [], "user_segment_id": None, "author_id": 9001, "promoted": False,
        "html_url": f"{HOST}/hc/fr/articles/{aid}", "created_at": "2026-10-01T08:00:00Z",
        "updated_at": updated, "edited_at": updated,
        "body": f"<h1>{title}</h1><p>Contenu <b>important</b> de {title}.</p>", **extra,
    }  # fmt: skip


A1 = article(1, "Réinitialiser son mot de passe", "2026-11-05T10:00:00Z")
A2 = article(2, "Brouillon", "2026-11-12T10:00:00Z", draft=True)
A3 = article(3, "Ancienne offre", "2026-11-15T10:00:00Z", label_names=["Outdated", "tarifs"], user_segment_id=500)
A4 = article(4, "Interne", "2026-11-16T10:00:00Z", user_segment_ids=[600, 601])
A5 = article(5, "Corrompu", "2026-11-14T10:00:00Z", body=12345)  # not a string: conversion fails
PAGES = {"": [A1, A2, A3], "p2": [A4, A5]}


def setup_hc(router, pages=None):
    pages = pages or PAGES

    def articles(request):
        after = request.url.params.get("page[after]", "")
        body = {"articles": pages[after], "meta": {"has_more": False}}
        if after == "" and "p2" in pages:
            body["meta"] = {"has_more": True, "after_cursor": "p2"}
            body["links"] = {"next": f"{HOST}{HC}/articles.json?page[size]=100&page[after]=p2"}
        return body

    router.add(f"{HC}/articles.json", articles)
    router.add(f"{HC}/fr/sections.json", {"sections": [{"id": 11, "name": "Compte", "category_id": 1}], "meta": {"has_more": False}})
    router.add(f"{HC}/fr/categories.json", {"categories": [{"id": 1, "name": "Aide utilisateur"}], "meta": {"has_more": False}})


def connector(cfg, router, **opts):
    options = {
        "subdomain": "acme", "email": "bot@acme.com", "api_token": "tok",
        "user_segment_acl": {"500": ["group:partners"]}, **opts,
    }  # fmt: skip
    return ZendeskConnector(cfg("zendesk", **options), transport=router.transport)


def test_registered():
    assert resolve("connector", "zendesk") is ZendeskConnector


async def test_full_sync(cfg, router, collect, h):
    setup_hc(router)
    events, cursor = await collect(connector(cfg, router))
    ev = h.by_id(events)

    expected = base64.b64encode(b"bot@acme.com/token:tok").decode()
    assert router.requests[0].headers["Authorization"] == f"Basic {expected}"
    assert h.kinds(events) == {
        "1:fr": "upsert", "2:fr": "upsert", "3:fr": "upsert", "4:fr": "upsert",
        "5:fr": "seen",  # conversion failed: kept, sync goes on
    }  # fmt: skip
    assert len(router.calls(f"{HC}/articles.json")) == 2  # cursor pagination followed

    d1 = ev["1:fr"].document
    md = d1.content.decode()
    assert md.startswith("# Réinitialiser son mot de passe")
    assert "| Fil d'Ariane | Aide utilisateur > Compte |" in md
    assert "## Réinitialiser son mot de passe\n\nContenu **important**" in md  # h1 demoted under title
    assert d1.status is DocumentStatus.ACTIVE and d1.acl == ["public"]  # no segment -> public
    assert d1.url == f"{HOST}/hc/fr/articles/1" and d1.language == "fr" and d1.mime_type == "text/markdown"
    assert d1.metadata["breadcrumb"] == "Aide utilisateur > Compte" and d1.metadata["section_id"] == 11
    assert d1.metadata["category"] == "Aide utilisateur" and d1.metadata["env"] == "test"
    assert d1.version == "2026-11-05T10:00:00Z" and d1.source_updated_at.year == 2026

    assert ev["2:fr"].document.status is DocumentStatus.DRAFT
    d3 = ev["3:fr"].document
    assert d3.status is DocumentStatus.OBSOLETE and d3.acl == ["group:partners"]
    assert d3.metadata["labels"] == ["Outdated", "tarifs"]
    assert ev["4:fr"].document.acl == ["zendesk-segment:600", "zendesk-segment:601"]  # never public

    # the failing article caps the cursor so it is retried
    assert h.cursor_of(cursor)["since"].startswith("2026-11-14T10:00")


async def test_incremental_seen_for_unchanged(cfg, router, collect, h):
    setup_hc(router)
    cursor = '{"since":"2026-11-13T00:00:00+00:00"}'
    events, new_cursor = await collect(connector(cfg, router), cursor)
    assert h.kinds(events) == {
        "1:fr": "seen", "2:fr": "seen", "3:fr": "upsert", "4:fr": "upsert", "5:fr": "seen",
    }  # fmt: skip
    assert h.cursor_of(new_cursor)["since"].startswith("2026-11-14T10:00")  # A5 failed -> floor


async def test_locales_use_per_locale_endpoints(cfg, router, collect, h):
    en = dict(article(1, "Reset password", "2026-11-05T10:00:00Z"), locale="en-us")
    router.add(f"{HC}/fr/articles.json", {"articles": [A1], "meta": {"has_more": False}})
    router.add(f"{HC}/en-us/articles.json", {"articles": [en], "meta": {"has_more": False}})
    router.add(f"{HC}/fr/sections.json", {"sections": [], "meta": {}})
    router.add(f"{HC}/fr/categories.json", {"categories": [], "meta": {}})
    router.add(f"{HC}/en-us/sections.json", {"sections": [{"id": 11, "name": "Account", "category_id": 1}], "meta": {}})
    router.add(f"{HC}/en-us/categories.json", {"categories": [{"id": 1, "name": "Help"}], "meta": {}})
    events, _ = await collect(connector(cfg, router, locales=["fr", "en-us"]))
    ev = h.by_id(events)
    assert list(ev) == ["1:fr", "1:en-us"]  # same article id, one document per locale
    assert ev["1:en-us"].document.language == "en"
    assert ev["1:en-us"].document.metadata["breadcrumb"] == "Help > Account"


async def test_legacy_next_page_pagination(cfg, router, collect):
    def legacy(request):
        if request.url.params.get("page") == "2":
            return {"articles": [A2], "next_page": None}
        return {"articles": [A1], "next_page": f"{HOST}{HC}/articles.json?page=2"}

    router.add(f"{HC}/articles.json", legacy)
    router.add(f"{HC}/fr/sections.json", {"sections": []})
    router.add(f"{HC}/fr/categories.json", {"categories": []})
    events, _ = await collect(connector(cfg, router))
    assert [e.source_id for e in events] == ["1:fr", "2:fr"]


async def test_taxonomy_failure_degrades_gracefully(cfg, router, collect):
    router.add(f"{HC}/articles.json", {"articles": [A1], "meta": {"has_more": False}})
    router.add(f"{HC}/fr/sections.json", {"error": "x"}, status=403)
    events, _ = await collect(connector(cfg, router))
    assert events[0].kind.value == "upsert" and "breadcrumb" not in events[0].document.metadata


async def test_oauth_and_fatal_error(cfg, router, collect):
    router.add(f"{HC}/articles.json", {"error": "Couldn't authenticate you"}, status=401)
    conn = ZendeskConnector(cfg("zendesk", subdomain="acme", oauth_token="o"), transport=router.transport)
    with pytest.raises(ConnectorError, match="401"):
        await collect(conn)
    assert router.requests[0].headers["Authorization"] == "Bearer o"
    assert await conn.healthcheck() is False


async def test_server_error_is_retried(cfg, router, collect):
    setup_hc(router, {"": [A1]})
    flaky = {"n": 0}
    inner = router.routes[-1]  # the articles route registered first

    def articles(request):
        flaky["n"] += 1
        if flaky["n"] == 1:
            return httpx.Response(503, headers={"Retry-After": "0"})
        return inner[3][0](request)

    router.add(f"{HC}/articles.json", articles)
    events, _ = await collect(connector(cfg, router))
    assert len(events) == 1 and flaky["n"] == 2


def test_option_validation(cfg):
    with pytest.raises(ConnectorError, match="subdomain"):
        ZendeskConnector(cfg("zendesk", email="a", api_token="b"))
    with pytest.raises(ConnectorError, match="oauth_token"):
        ZendeskConnector(cfg("zendesk", subdomain="acme"))
