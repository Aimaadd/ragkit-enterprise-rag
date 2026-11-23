from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from ragkit.connectors.confluence import ConfluenceConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import DocumentStatus
from ragkit.core.registry import resolve

W = "/wiki/rest/api"


def page(pid: str, title: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": pid,
        "type": "page",
        "status": "current",
        "title": title,
        "space": {"key": "HR", "name": "People", "status": "current"},
        "version": {"number": 4, "when": "2025-02-01T10:00:00.000Z", "by": {"displayName": "Bob"}},
        "ancestors": [{"id": "10", "title": "Home"}, {"id": "11", "title": "Guides"}],
        "history": {"createdBy": {"displayName": "Alice", "email": "alice@x.com"}, "createdDate": "2024-01-01T00:00:00Z"},
        "metadata": {"labels": {"results": [{"name": "onboarding"}]}},
        "body": {"export_view": {"value": f"<p>Body of {title}</p>"}},
        "_links": {"webui": f"/spaces/HR/pages/{pid}/{title}"},
        **extra,
    }


def restriction(users: list[dict] | None = None, groups: list[dict] | None = None) -> dict[str, Any]:
    return {
        "operation": "read",
        "restrictions": {
            "user": {"results": users or []},
            "group": {"results": groups or []},
        },
    }


def _connector(make_config, router, **options):  # noqa: ANN001
    options.setdefault("base_url", "https://acme.atlassian.net")
    options.setdefault("email", "bot@acme.com")
    options.setdefault("api_token", "tok")
    cfg = make_config("confluence", options=options, default_acl=["group:fallback"])
    return ConfluenceConnector(cfg, transport=router.transport)


def _search(router, handler) -> None:  # noqa: ANN001
    router.get(rf"{W}/content/search", handler)


async def test_full_sync_page_document_and_ancestor_restrictions(router, make_config, collect, by_kind):
    seen_cql: list[str] = []

    def search(request: httpx.Request) -> Any:
        seen_cql.append(request.url.params["cql"])
        return {"results": [page("2", "Onboarding", metadata={"labels": {"results": [{"name": "Obsolete"}]}})]}

    _search(router, search)
    router.get(rf"{W}/content/2/restriction/byOperation/read", restriction())
    router.get(rf"{W}/content/10/restriction/byOperation/read", restriction())
    router.get(
        rf"{W}/content/11/restriction/byOperation/read",
        restriction(
            users=[{"accountId": "acc-1", "email": "Carol@x.com"}, {"accountId": "acc-2"}],
            groups=[{"name": "hr-team"}],
        ),
    )
    conn = _connector(make_config, router, spaces=["HR", 'W"X'], cql_extra="label != draft")
    events = by_kind(await collect(conn))
    (event,) = events["upsert"]
    doc = event.document
    assert seen_cql == ['type = page AND space in ("HR","W\\"X") AND (label != draft)']
    assert doc.mime_type == "text/html"
    html = doc.content.decode()
    assert "<h1>Onboarding</h1><p>Body of Onboarding</p>" in html
    assert doc.url == "https://acme.atlassian.net/wiki/spaces/HR/pages/2/Onboarding"
    assert doc.version == "4" and doc.owner == "alice@x.com"
    assert doc.source_updated_at == datetime(2025, 2, 1, 10, 0, tzinfo=UTC)
    assert doc.status is DocumentStatus.OBSOLETE  # 'Obsolete' label (case-insensitive)
    assert doc.metadata["breadcrumb"] == "Home > Guides"
    assert doc.metadata["labels"] == ["Obsolete"] and doc.metadata["space_key"] == "HR"
    assert doc.acl == ["user:carol@x.com", "user:acc-2", "group:hr-team"]
    assert not events["seen"]
    assert conn.emits_deletes is False
    assert json.loads(conn.next_cursor())["since"]
    # Cloud basic auth
    auth = router.calls[0].headers["Authorization"]
    assert base64.b64decode(auth.split()[1]) == b"bot@acme.com:tok"


async def test_incremental_cql_seen_for_unchanged_and_paging(router, make_config, collect, by_kind):
    queries: list[tuple[str, str | None]] = []

    def search(request: httpx.Request) -> Any:
        cql = request.url.params["cql"]
        queries.append((cql, request.url.params.get("cursor")))
        if "lastmodified" in cql:
            return {"results": [page("2", "Changed")]}
        if request.url.params.get("cursor") == "c2":
            return {"results": [{"id": "3"}]}
        return {
            "results": [{"id": "1"}, {"id": "2"}],
            "_links": {"next": f"/rest/api/content/search?cql={request.url.params['cql']}&limit=100&cursor=c2"},
        }

    _search(router, search)
    router.get(rf"{W}/content/\d+/restriction/byOperation/read", restriction())
    conn = _connector(make_config, router, overlap_minutes=10)
    cursor = json.dumps({"since": "2025-02-01T10:30:00+00:00"})
    events = by_kind(await collect(conn, cursor))

    assert [e.source_id for e in events["upsert"]] == ["2"]
    assert sorted(e.source_id for e in events["seen"]) == ["1", "3"]  # 2 is not reported twice
    assert not events["delete"]
    assert 'type = page AND lastmodified >= "2025-02-01 10:20"' in [q for q, _ in queries]
    assert ("type = page", "c2") in queries  # paging through _links.next
    new_since = datetime.fromisoformat(json.loads(conn.next_cursor())["since"])
    assert new_since > datetime(2025, 2, 1, tzinfo=UTC)


async def test_listing_failure_aborts_instead_of_reporting_partial_set(router, make_config, collect):
    _search(router, (500, {"message": "boom"}))
    conn = _connector(make_config, router)
    with pytest.raises(ConnectorError):
        await collect(conn, json.dumps({"since": "2025-02-01T10:30:00+00:00"}))
    assert conn.next_cursor() is None


async def test_space_acl_fallback_and_default(router, make_config, collect):
    _search(router, {"results": [page("2", "A"), page("3", "B", space={"key": "OPS", "name": "Ops"})]})
    router.get(rf"{W}/content/\d+/restriction/byOperation/read", restriction())
    conn = _connector(make_config, router, space_acl={"HR": ["group:hr", "user:boss@x.com"]})
    docs = {e.source_id: e.document for e in await collect(conn)}
    assert docs["2"].acl == ["group:hr", "user:boss@x.com"]
    assert docs["3"].acl == []  # -> default_acl downstream


async def test_restrictions_intersection_and_smallest_set(router, make_config, collect):
    _search(router, {"results": [page("2", "A"), page("3", "B")]})
    restrictions = {
        "2": restriction(groups=[{"name": "eng"}, {"name": "hr"}]),
        "10": restriction(groups=[{"name": "hr"}, {"name": "ops"}]),
        "11": restriction(),
        "3": restriction(users=[{"email": "a@x.com"}]),
    }
    router.get(rf"{W}/content/(\d+)/restriction/byOperation/read", lambda r: restrictions[r.url.path.split("/")[-4]])
    docs = {e.source_id: e.document for e in await collect(_connector(make_config, router))}
    assert docs["2"].acl == ["group:hr"]
    # page 3: {user a} ∩ ancestor 10 {hr, ops} is empty -> fail closed to the smallest set
    assert docs["3"].acl == ["user:a@x.com"]


async def test_restriction_error_falls_back_to_default_acl(router, make_config, collect, caplog):
    _search(router, {"results": [page("2", "A")]})
    router.get(rf"{W}/content/\d+/restriction/byOperation/read", (500, {"message": "x"}))
    with caplog.at_level("WARNING"):
        (event,) = await collect(_connector(make_config, router))
    assert event.document.acl == [] and "default_acl" in caplog.text


async def test_datacenter_pat_context_path_and_storage_format(router, make_config, collect):
    def search(request: httpx.Request) -> Any:
        if request.url.params.get("cursor"):
            return {"results": [page("3", "Two", body={"storage": {"value": "<p>stored</p>"}})]}
        return {
            "results": [page("2", "One", body={"storage": {"value": "<p>s1</p>"}})],
            "_links": {"base": "https://wiki.corp/confluence", "next": "/confluence/rest/api/content/search?cql=x&cursor=2"},
        }

    router.get(r"/confluence/rest/api/content/search", search)
    router.get(r"/confluence/rest/api/content/\d+/restriction/byOperation/read", restriction())
    conn = _connector(
        make_config,
        router,
        deployment="datacenter",
        base_url="https://wiki.corp/confluence",
        pat="PAT123",
        email=None,
        api_token=None,
        body_format="storage",
        principal_format={"user": "u:{id}"},
    )
    docs = await collect(conn)
    assert [e.source_id for e in docs] == ["2", "3"]
    assert b"<p>stored</p>" in docs[1].document.content
    assert docs[0].document.url == "https://wiki.corp/confluence/spaces/HR/pages/2/One"
    assert all(r.headers["Authorization"] == "Bearer PAT123" for r in router.calls)
    expand = router.calls[0].url.params["expand"]
    assert "body.storage" in expand


async def test_archived_space_pages_are_obsolete(router, make_config, collect):
    _search(router, {"results": [page("2", "Old", space={"key": "ARC", "name": "Arch", "status": "archived"})]})
    router.get(rf"{W}/content/\d+/restriction/byOperation/read", restriction())
    conn = _connector(make_config, router, include_archived=True)
    (event,) = await collect(conn)
    assert event.document.status is DocumentStatus.OBSOLETE
    assert router.calls[0].url.params["includeArchivedSpaces"] == "true"


def att(aid: str, title: str, container: str = "2", size: int = 10) -> dict[str, Any]:
    return {
        "id": aid,
        "type": "attachment",
        "title": title,
        "extensions": {"mediaType": "application/pdf", "fileSize": size},
        "version": {"number": 2, "when": "2025-02-02T00:00:00Z", "by": {"displayName": "Bob"}},
        "container": {"id": container, "type": "page"},
        "_links": {"download": f"/download/attachments/{container}/{title}?version=2"},
    }


async def test_attachments_acl_from_container_and_failure_isolated(router, make_config, collect, by_kind):
    def search(request: httpx.Request) -> Any:
        if "attachment" in request.url.params["cql"]:
            return {"results": [att("att1", "ok.pdf"), att("att2", "locked.pdf"), att("att3", "huge.pdf", size=999_999_999)]}
        return {"results": [page("2", "Host")]}

    _search(router, search)
    router.get(rf"{W}/content/2", page("2", "Host"))
    router.get(rf"{W}/content/\d+/restriction/byOperation/read", lambda r: restriction(groups=[{"name": "hr"}]) if "/2/" in r.url.path else restriction())
    router.get(r"/wiki/download/attachments/2/ok\.pdf", b"%PDF-ok")
    router.get(r"/wiki/download/attachments/2/locked\.pdf", httpx.Response(403, text="nope"))
    conn = _connector(make_config, router, include_attachments=True)
    events = by_kind(await collect(conn))
    docs = {e.source_id: e.document for e in events["upsert"]}
    assert set(docs) == {"2", "att1"}
    assert docs["att1"].content == b"%PDF-ok" and docs["att1"].mime_type == "application/pdf"
    assert docs["att1"].acl == ["group:hr"]
    assert docs["att1"].metadata["parent_title"] == "Host"
    assert docs["att1"].url.endswith("/spaces/HR/pages/2/Host")
    # failing + oversized attachments are kept alive (SEEN), never raise
    assert sorted(e.source_id for e in events["seen"]) == ["att2", "att3"]
    assert json.loads(conn.next_cursor())["retry"] == {"att2": 1}


async def test_retry_pending_item_next_sync(router, make_config, collect, by_kind):
    def search(request: httpx.Request) -> Any:
        return {"results": []} if "lastmodified" in request.url.params["cql"] else {"results": [{"id": "att2"}]}

    _search(router, search)
    router.get(rf"{W}/content/att2", att("att2", "locked.pdf"))
    router.get(rf"{W}/content/2", page("2", "Host"))
    router.get(rf"{W}/content/\d+/restriction/byOperation/read", restriction())
    router.get(r"/wiki/download/attachments/2/locked\.pdf", b"now ok")
    conn = _connector(make_config, router, include_attachments=True)
    cursor = json.dumps({"since": "2025-02-01T00:00:00+00:00", "retry": {"att2": 1}})
    events = by_kind(await collect(conn, cursor))
    assert [e.document.content for e in events["upsert"]] == [b"now ok"]
    assert not events["seen"] and json.loads(conn.next_cursor())["retry"] == {}


async def test_healthcheck(router, make_config):
    router.get(rf"{W}/space", {"results": []})
    assert await _connector(make_config, router).healthcheck() is True
    assert await _connector(make_config, router, base_url="https://other.atlassian.net").healthcheck() is True
    router.routes.clear()
    assert await _connector(make_config, router).healthcheck() is False


def test_option_validation(make_config):
    with pytest.raises(ConnectorError, match="authentication missing"):
        ConfluenceConnector(make_config("confluence", options={"base_url": "https://x"}))
    with pytest.raises(ConnectorError, match="base_url"):
        ConfluenceConnector(make_config("confluence", options={"pat": "p"}))
    with pytest.raises(ConnectorError, match=r"\{id\}"):
        ConfluenceConnector(
            make_config("confluence", options={"base_url": "https://x", "pat": "p", "principal_format": {"user": "user:"}})
        )


def test_registered():
    assert resolve("connector", "confluence") is ConfluenceConnector
