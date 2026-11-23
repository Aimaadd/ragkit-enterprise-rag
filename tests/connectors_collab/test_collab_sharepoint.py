from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ragkit.connectors._msgraph import GraphAuth, map_permissions
from ragkit.connectors.onedrive import OneDriveConnector
from ragkit.connectors.sharepoint import SharePointConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.registry import resolve

G = "https://graph.microsoft.com/v1.0"
SITE_ID = "contoso.sharepoint.com,sid,wid"
DRIVE = "b!lib"


async def _token() -> str:
    return "tok"


def _file(item_id: str, name: str, *, path: str | None = "/drives/b!lib/root:/HR", size: int = 12) -> dict:
    item: dict[str, Any] = {
        "id": item_id,
        "name": name,
        "size": size,
        "file": {"mimeType": "application/pdf"},
        "webUrl": f"https://contoso.sharepoint.com/sites/hr/Shared%20Documents/{name}",
        "eTag": f'"{{{item_id}}},2"',
        "lastModifiedDateTime": "2025-01-02T10:11:12.1234567Z",
        "createdBy": {"user": {"displayName": "Alice", "email": "alice@x.com"}},
        "parentReference": {"id": "f1", "driveId": DRIVE},
    }
    if path is not None:
        item["parentReference"]["path"] = path
    return item


PERMS = {
    "value": [
        {"roles": ["owner"], "grantedToV2": {"user": {"id": "u1", "email": "Alice@x.com"}}},
        {"roles": ["read"], "link": {"scope": "organization", "type": "view"}},
        {
            "roles": ["read"],
            "link": {"scope": "users"},
            "grantedToIdentitiesV2": [{"group": {"id": "g1", "email": "hr@x.com"}}, {"user": {"id": "u2"}}],
        },
        {"roles": ["write"], "grantedToV2": {"siteGroup": {"displayName": "HR Members", "loginName": "HR Members"}}},
    ]
}


def _setup(router, *, delta=None, perms=None, content=None):  # noqa: ANN001
    router.get(
        r"/v1\.0/sites/contoso\.sharepoint\.com:/sites/hr",
        {"id": SITE_ID, "displayName": "HR", "webUrl": "https://contoso.sharepoint.com/sites/hr"},
    )
    router.get(
        r"/v1\.0/sites/contoso\.sharepoint\.com,sid,wid/drives",
        {
            "value": [
                {"id": DRIVE, "name": "Documents", "driveType": "documentLibrary"},
                {"id": "b!hold", "name": "Preservation Hold Library", "driveType": "documentLibrary"},
            ]
        },
    )
    router.get(r"/v1\.0/drives/b!lib/root/delta", delta)
    router.get(r"/v1\.0/drives/b!lib/items/[^/]+/permissions", perms or PERMS)
    router.get(
        r"/v1\.0/drives/b!lib/items/f1",
        {"id": "f1", "name": "HR", "parentReference": {"path": "/drives/b!lib/root:"}},
    )
    router.get(
        r"/v1\.0/drives/b!lib/items/[^/]+/content",
        content or (lambda req: f"content of {req.url.path.split('/')[-2]}".encode()),
    )


def _connector(make_config, router, **options):  # noqa: ANN001
    options.setdefault("site_urls", ["https://contoso.sharepoint.com/sites/hr"])
    options.setdefault("drive_names", ["Documents"])
    options.setdefault("principal_mapping", {"g1": "group:hr-team"})
    cfg = make_config("sharepoint", options=options, default_acl=["group:fallback"], metadata={"env": "t"})
    return SharePointConnector(cfg, transport=router.transport, token_provider=_token)


def _delta_pages(request: httpx.Request) -> dict:
    token = request.url.params.get("token")
    if token is None:
        return {
            "value": [
                {"id": "f1", "name": "HR", "folder": {}, "parentReference": {"path": "/drives/b!lib/root:"}},
                _file("i1", "policy.pdf"),
                _file("i2", "faq.pdf", path=None),  # delta without parentReference.path
                {"id": "i4", "deleted": {"state": "deleted"}},
            ],
            "@odata.nextLink": f"{G}/drives/b!lib/root/delta?token=p2",
        }
    return {
        "value": [_file("i5", "setup.exe"), _file("i6", "big.pdf", size=500 * 1024 * 1024)],
        "@odata.deltaLink": f"{G}/drives/b!lib/root/delta?token=D1",
    }


async def test_full_sync_paging_acl_and_metadata(router, make_config, collect, by_kind):
    _setup(router, delta=_delta_pages)
    conn = _connector(make_config, router, include_extensions=["pdf", ".docx"])
    events = by_kind(await collect(conn))

    upserts = {e.source_id: e.document for e in events["upsert"]}
    assert set(upserts) == {f"{DRIVE}:i1", f"{DRIVE}:i2"}  # exe + oversized skipped on full sync
    doc = upserts[f"{DRIVE}:i1"]
    assert doc.content == b"content of i1"
    assert doc.title == "policy" and doc.filename == "policy.pdf"
    assert doc.owner == "alice@x.com"
    assert doc.source_updated_at is not None and doc.source_updated_at.year == 2025
    assert doc.metadata["site"] == "HR" and doc.metadata["path"] == "/HR/policy.pdf"
    assert doc.metadata["env"] == "t"
    assert doc.url.endswith("policy.pdf")
    assert doc.acl == [
        "user:alice@x.com",
        "public",  # organization link -> org_wide_principal default
        "group:hr-team",  # mapped through principal_mapping
        "user:u2",
        "group:HR Members",
    ]
    # path rebuilt from the parent chain when delta omits it
    assert upserts[f"{DRIVE}:i2"].metadata["folder"] == "/HR"
    assert [e.source_id for e in events["delete"]] == [f"{DRIVE}:i4"]
    assert conn.emits_deletes is True
    cursor = json.loads(conn.next_cursor())
    assert cursor["drives"][DRIVE].endswith("token=D1")
    # the Preservation Hold Library was filtered out by drive_names
    assert not any("b!hold" in p for p in router.paths())


async def test_incremental_resumes_from_delta_link(router, make_config, collect, by_kind):
    _setup(router, delta=_delta_pages)
    conn = _connector(make_config, router)
    await collect(conn)
    first_cursor = conn.next_cursor()

    seen_urls: list[str] = []

    def second(request: httpx.Request) -> dict:
        seen_urls.append(str(request.url))
        return {
            "value": [_file("i1", "policy.pdf"), {"id": "i2", "deleted": {"state": "deleted"}}],
            "@odata.deltaLink": f"{G}/drives/b!lib/root/delta?token=D2",
        }

    router.routes = [r for r in router.routes if "delta" not in r[1].pattern]
    router.get(r"/v1\.0/drives/b!lib/root/delta", second)

    conn2 = _connector(make_config, router)
    events = by_kind(await collect(conn2, first_cursor))
    assert seen_urls == [f"{G}/drives/b!lib/root/delta?token=D1"]
    assert [e.source_id for e in events["delete"]] == [f"{DRIVE}:i2"]
    assert [e.source_id for e in events["upsert"]] == [f"{DRIVE}:i1"]  # sharing/content change
    assert json.loads(conn2.next_cursor())["drives"][DRIVE].endswith("token=D2")


async def test_incremental_item_leaving_scope_is_deleted(router, make_config, collect, by_kind):
    _setup(router, delta=_delta_pages)
    cursor = json.dumps({"drives": {DRIVE: f"{G}/drives/b!lib/root/delta?token=D1"}})
    router.routes = [r for r in router.routes if "delta" not in r[1].pattern]
    router.get(
        r"/v1\.0/drives/b!lib/root/delta",
        {
            "value": [_file("i1", "moved.pdf", path="/drives/b!lib/root:/Archive")],
            "@odata.deltaLink": f"{G}/drives/b!lib/root/delta?token=D2",
        },
    )
    conn = _connector(make_config, router, include_folders=["HR"])
    events = by_kind(await collect(conn, cursor))
    assert [e.source_id for e in events["delete"]] == [f"{DRIVE}:i1"]
    assert not events["upsert"]


async def test_410_triggers_full_resync(router, make_config, collect, by_kind):
    calls: list[str | None] = []

    def delta(request: httpx.Request) -> Any:
        token = request.url.params.get("token")
        calls.append(token)
        if token == "OLD":
            return (410, {"error": {"code": "resyncRequired"}})
        return {
            "value": [_file("i1", "policy.pdf")],
            "@odata.deltaLink": f"{G}/drives/b!lib/root/delta?token=NEW",
        }

    _setup(router, delta=delta)
    cursor = json.dumps({"drives": {DRIVE: f"{G}/drives/b!lib/root/delta?token=OLD"}})
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn, cursor))
    assert calls == ["OLD", None]  # expired token, then enumeration from scratch
    assert len(events["upsert"]) == 1
    assert json.loads(conn.next_cursor())["drives"][DRIVE].endswith("token=NEW")


async def test_failing_item_does_not_abort_and_is_retried(router, make_config, collect, by_kind):
    def delta(request: httpx.Request) -> dict:
        return {
            "value": [_file("bad", "broken.pdf"), _file("i1", "ok.pdf")],
            "@odata.deltaLink": f"{G}/drives/b!lib/root/delta?token=D1",
        }

    def content(request: httpx.Request) -> httpx.Response:
        if "/bad/" in request.url.path:
            return httpx.Response(403, json={"error": "forbidden"})
        return httpx.Response(200, content=b"ok")

    _setup(router, delta=delta, content=content)
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn))
    assert [e.source_id for e in events["upsert"]] == [f"{DRIVE}:i1"]
    state = json.loads(conn.next_cursor())
    assert state["retry"] == {f"{DRIVE}:bad": 1}
    assert state["drives"][DRIVE]  # the delta still advanced

    # next sync: the failing item is fetched again and now works
    router.routes = [r for r in router.routes if "content" not in r[1].pattern and "items/f1" not in r[1].pattern]
    router.get(r"/v1\.0/drives/b!lib/items/bad/content", b"fixed")
    router.get(r"/v1\.0/drives/b!lib/items/bad", _file("bad", "broken.pdf"))
    router.get(
        r"/v1\.0/drives/b!lib/items/f1",
        {"id": "f1", "name": "HR", "parentReference": {"path": "/drives/b!lib/root:"}},
    )
    router.routes = [r for r in router.routes if "delta" not in r[1].pattern]
    router.get(
        r"/v1\.0/drives/b!lib/root/delta",
        {"value": [], "@odata.deltaLink": f"{G}/drives/b!lib/root/delta?token=D2"},
    )
    conn2 = _connector(make_config, router)
    events2 = by_kind(await collect(conn2, conn.next_cursor()))
    assert [e.document.content for e in events2["upsert"]] == [b"fixed"]
    assert json.loads(conn2.next_cursor())["retry"] == {}


async def test_permission_failure_falls_back_to_default_acl(router, make_config, collect, by_kind, caplog):
    _setup(router, delta=_delta_pages)
    router.routes = [r for r in router.routes if "permissions" not in r[1].pattern]
    router.get(r"/v1\.0/drives/b!lib/items/[^/]+/permissions", (403, {"error": "denied"}))
    conn = _connector(make_config, router)
    with caplog.at_level("WARNING"):
        events = by_kind(await collect(conn))
    assert all(e.document.acl == [] for e in events["upsert"])  # empty -> default_acl downstream
    assert "ACL" in caplog.text and "default_acl" in caplog.text


async def test_fetch_permissions_disabled(router, make_config, collect):
    _setup(router, delta=_delta_pages)
    conn = _connector(make_config, router, fetch_permissions=False)
    await collect(conn)
    assert not any("permissions" in p for p in router.paths())


async def test_site_pages_incremental_and_deletion(router, make_config, collect, by_kind):
    _setup(
        router,
        delta=lambda r: {"value": [], "@odata.deltaLink": f"{G}/drives/b!lib/root/delta?token=D1"},
    )
    page = {
        "id": "p1",
        "name": "Home.aspx",
        "title": "Welcome <HR>",
        "webUrl": "https://contoso.sharepoint.com/sites/hr/SitePages/Home.aspx",
        "lastModifiedDateTime": "2025-01-01T00:00:00Z",
        "publishingState": {"level": "published", "versionId": "3.0"},
    }
    full = {
        **page,
        "canvasLayout": {
            "horizontalSections": [
                {"columns": [{"webparts": [{"@odata.type": "#microsoft.graph.textWebPart", "innerHtml": "<p>Hello</p>"}]}]}
            ]
        },
    }
    router.get(r"/v1\.0/sites/contoso\.sharepoint\.com,sid,wid/pages/microsoft\.graph\.sitePage", {"value": [page]})
    router.get(r"/v1\.0/sites/contoso\.sharepoint\.com,sid,wid/pages/p1/microsoft\.graph\.sitePage", full)
    conn = _connector(make_config, router, include_pages=True, pages_acl=["group:staff"])
    events = by_kind(await collect(conn))
    (page_event,) = events["upsert"]
    html = page_event.document.content.decode()
    assert "<p>Hello</p>" in html and "&lt;HR&gt;" in html
    assert page_event.document.acl == ["group:staff"] and page_event.document.version == "3.0"

    # unchanged -> SEEN; removed -> DELETE
    events2 = by_kind(await collect(_connector(make_config, router, include_pages=True), conn.next_cursor()))
    assert [e.source_id for e in events2["seen"]] == [f"{SITE_ID}:page:p1"]
    router.routes = [r for r in router.routes if r[1].pattern != r"/v1\.0/sites/contoso\.sharepoint\.com,sid,wid/pages/microsoft\.graph\.sitePage"]
    router.get(r"/v1\.0/sites/contoso\.sharepoint\.com,sid,wid/pages/microsoft\.graph\.sitePage", {"value": []})
    events3 = by_kind(await collect(_connector(make_config, router, include_pages=True), conn.next_cursor()))
    assert [e.source_id for e in events3["delete"]] == [f"{SITE_ID}:page:p1"]


async def test_onedrive_user_drives(router, make_config, collect, by_kind):
    router.get(r"/v1\.0/users/bob@x\.com/drive", {"id": "b!bob", "name": "OneDrive", "webUrl": "https://x-my/personal/bob"})
    router.get(
        r"/v1\.0/drives/b!bob/root/delta",
        {"value": [_file("o1", "notes.pdf", path="/drives/b!bob/root:")], "@odata.deltaLink": f"{G}/drives/b!bob/root/delta?token=Z"},
    )
    router.get(r"/v1\.0/drives/b!bob/items/o1/permissions", {"value": []})
    router.get(r"/v1\.0/drives/b!bob/items/o1/content", b"n")
    cfg = make_config("onedrive", options={"users": ["bob@x.com"]})
    conn = OneDriveConnector(cfg, transport=router.transport, token_provider=_token)
    events = by_kind(await collect(conn))
    (e,) = events["upsert"]
    assert e.source_system == "onedrive" and e.document.source_system == "onedrive"
    assert e.document.metadata["site"] == "bob@x.com"
    assert await conn.healthcheck() is True


def test_option_validation(make_config):
    with pytest.raises(ConnectorError, match="site_urls"):
        SharePointConnector(make_config("sharepoint", options={"tenant_id": "t", "client_id": "c", "client_secret": "s"}))
    with pytest.raises(ConnectorError, match="client_secret"):
        SharePointConnector(make_config("sharepoint", options={"site_ids": ["s"], "tenant_id": "t", "client_id": "c"}))
    with pytest.raises(ConnectorError, match="users"):
        OneDriveConnector(make_config("onedrive", options={}), token_provider=_token)
    with pytest.raises(ConnectorError, match="bogus"):
        SharePointConnector(make_config("sharepoint", options={"site_ids": ["s"], "bogus": 1}), token_provider=_token)


def test_registry_resolves_both_modules():
    assert resolve("connector", "sharepoint") is SharePointConnector
    assert resolve("connector", "onedrive") is OneDriveConnector


async def test_healthcheck_false_on_error(router, make_config):
    conn = _connector(make_config, router)
    assert await conn.healthcheck() is False  # no route -> 404


def test_map_permissions_special_cases():
    from ragkit.connectors._collab import AclMapper, CollabOptions

    acl = AclMapper(CollabOptions(org_wide_principal="org:all", principal_format={"group": "grp:{id}"}))
    perms = [
        {"link": {"scope": "anonymous"}},
        {"grantedToV2": {"siteUser": {"loginName": "c:0-.f|rolemanager|spo-grid-all-users/tid"}}},
        {"grantedToV2": {"siteUser": {"loginName": "i:0#.f|membership|carol@x.com"}}},
        {"grantedToV2": {"group": {"id": "g9"}}},
        {"grantedToV2": {"application": {"id": "app"}}},
    ]
    assert map_permissions(perms, acl, "public") == ["public", "org:all", "user:carol@x.com", "grp:g9"]


class _FakeMsal:
    def __init__(self, results):  # noqa: ANN001
        self.results = list(results)
        self.calls = 0

    def acquire_token_for_client(self, scopes):  # noqa: ANN001
        self.calls += 1
        return self.results.pop(0)


async def test_graph_auth_caches_and_reports_errors():
    app = _FakeMsal([{"access_token": "A", "expires_in": 3600}, {"error": "x", "error_description": "bad secret"}])
    auth = GraphAuth(app=app)
    assert await auth.token() == "A"
    assert await auth.token() == "A"
    assert app.calls == 1
    auth._expires_at = 0
    with pytest.raises(ConnectorError, match="bad secret"):
        await auth.token()
