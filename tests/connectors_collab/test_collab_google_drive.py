from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ragkit.connectors._google import GoogleAuth
from ragkit.connectors.google_drive import GoogleDriveConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.registry import resolve

DOC = "application/vnd.google-apps.document"
SHEET = "application/vnd.google-apps.spreadsheet"
SLIDES = "application/vnd.google-apps.presentation"
FOLDER = "application/vnd.google-apps.folder"


async def _token() -> str:
    return "gtok"


def gfile(fid: str, name: str, mime: str = "application/pdf", **extra: Any) -> dict[str, Any]:
    return {
        "id": fid,
        "name": name,
        "mimeType": mime,
        "modifiedTime": "2025-03-01T08:00:00.000Z",
        "version": "7",
        "size": "100",
        "webViewLink": f"https://drive.google.com/file/d/{fid}/view",
        "parents": ["root1"],
        "driveId": "d1",
        "owners": [{"emailAddress": "owner@corp.com", "displayName": "Owner"}],
        **extra,
    }


PERMS = {
    "permissions": [
        {"id": "1", "type": "user", "role": "owner", "emailAddress": "Owner@corp.com"},
        {"id": "2", "type": "group", "role": "reader", "emailAddress": "eng@corp.com"},
        {"id": "3", "type": "domain", "role": "reader", "domain": "corp.com"},
        {"id": "4", "type": "user", "role": "reader", "emailAddress": "gone@corp.com", "deleted": True},
    ]
}


def _setup(router, files: list[dict[str, Any]] | None = None, **routes: Any) -> None:  # noqa: ANN001
    files = files if files is not None else []
    router.get(r"/drive/v3/changes/startPageToken", {"startPageToken": "100"})
    router.get(r"/drive/v3/files", routes.pop("list", {"files": files}))
    router.get(r"/drive/v3/files/root1", {"id": "root1", "name": "Policies", "parents": ["d1"]})
    router.get(r"/drive/v3/files/d1", {"id": "d1", "name": "Corp Drive"})
    router.get(r"/drive/v3/files/[^/]+/permissions", routes.pop("perms", PERMS))
    router.get(
        r"/drive/v3/files/[^/]+/export",
        routes.pop("export", lambda r: f"export:{r.url.path.split('/')[-2]}:{r.url.params['mimeType']}".encode()),
    )
    router.get(
        r"/drive/v3/files/[^/]+",
        routes.pop("media", lambda r: f"media:{r.url.path.split('/')[-1]}".encode()),
    )


def _connector(make_config, router, **options):  # noqa: ANN001
    options.setdefault("drive_ids", ["d1"])
    cfg = make_config("google_drive", options=options, default_acl=["group:fallback"])
    return GoogleDriveConnector(cfg, transport=router.transport, token_provider=_token)


def _media(request: httpx.Request) -> Any:
    fid = request.url.path.split("/")[-1]
    if request.url.params.get("alt") != "media":
        return {"id": fid, "name": fid}
    if fid == "bad":
        return httpx.Response(403, json={"error": {"errors": [{"reason": "cannotDownloadFile"}]}})
    return f"media:{fid}".encode()


async def test_full_sync_exports_acl_paging_and_start_token_first(router, make_config, collect, by_kind):
    pages = {
        None: {
            "files": [gfile("f1", "Handbook", DOC), gfile("f2", "Budget", SHEET)],
            "nextPageToken": "n2",
        },
        "n2": {
            "files": [
                gfile("f3", "Deck", SLIDES),
                gfile("f4", "policy.pdf"),
                gfile("f5", "Sketch", "application/vnd.google-apps.drawing"),
                gfile("f6", "Link", "application/vnd.google-apps.shortcut"),
                gfile("f7", "huge.bin", "application/octet-stream", size=str(500 * 1024 * 1024)),
            ]
        },
    }
    _setup(router, list=lambda r: pages[r.url.params.get("pageToken")], media=_media)
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn))

    docs = {e.source_id: e.document for e in events["upsert"]}
    assert set(docs) == {"f1", "f2", "f3", "f4"}
    assert (docs["f1"].mime_type, docs["f1"].filename) == ("text/html", "Handbook.html")
    assert docs["f1"].content == b"export:f1:text/html"
    assert (docs["f2"].mime_type, docs["f2"].filename) == ("text/csv", "Budget.csv")
    assert docs["f3"].mime_type == "text/plain"
    assert docs["f4"].content == b"media:f4" and docs["f4"].title == "policy"
    assert docs["f4"].acl == ["user:owner@corp.com", "group:eng@corp.com", "public"]
    assert docs["f4"].version == "7" and docs["f4"].owner == "owner@corp.com"
    assert docs["f4"].metadata["path"] == "Corp Drive/Policies/policy.pdf"
    assert docs["f4"].metadata["drive"] == "Corp Drive"
    assert docs["f4"].url.endswith("/view")
    assert not events["delete"]

    paths = router.paths()
    assert paths.index("/drive/v3/changes/startPageToken") < paths.index("/drive/v3/files")
    list_params = [r.url.params for r in router.calls if r.url.path == "/drive/v3/files"]
    assert list_params[0]["corpora"] == "drive" and list_params[0]["driveId"] == "d1"
    assert list_params[0]["supportsAllDrives"] == "true"
    assert json.loads(conn.next_cursor())["tokens"] == {"drive:d1": "100"}


async def test_anyone_and_domain_mapping_options(router, make_config, collect):
    perms = {
        "permissions": [
            {"type": "anyone", "role": "reader"},
            {"type": "domain", "domain": "partner.com", "role": "reader"},
            {"type": "user", "role": "reader", "emailAddress": "x@corp.com"},
        ]
    }
    _setup(router, [gfile("f1", "a.pdf")], perms=perms, media=_media)
    conn = _connector(
        make_config,
        router,
        org_wide_principal="org:corp",
        anonymous_principal="link:anyone",
        principal_mapping={"domain:partner.com": "group:partners", "x@corp.com": "user:x"},
    )
    (event,) = await collect(conn)
    assert event.document.acl == ["link:anyone", "group:partners", "user:x"]


async def test_incremental_changes_paging_deletes_and_new_token(router, make_config, collect, by_kind):
    changes = {
        "T1": {
            "changes": [
                {"changeType": "file", "fileId": "f4", "removed": True},
                {"changeType": "file", "fileId": "f5", "file": gfile("f5", "old.pdf", trashed=True)},
                {"changeType": "file", "fileId": "f1", "file": gfile("f1", "Handbook", DOC)},
                {"changeType": "drive", "driveId": "d9"},
            ],
            "nextPageToken": "T2",
        },
        "T2": {
            "changes": [{"changeType": "file", "fileId": "f8", "file": gfile("f8", "new.pdf")}],
            "newStartPageToken": "200",
        },
    }
    _setup(router, media=_media)
    router.get(r"/drive/v3/changes", lambda r: changes[r.url.params["pageToken"]])
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn, json.dumps({"tokens": {"drive:d1": "T1"}})))
    assert sorted(e.source_id for e in events["delete"]) == ["f4", "f5"]
    assert sorted(e.source_id for e in events["upsert"]) == ["f1", "f8"]
    assert json.loads(conn.next_cursor())["tokens"] == {"drive:d1": "200"}
    first = next(r for r in router.calls if r.url.path == "/drive/v3/changes")
    assert first.url.params["includeRemoved"] == "true" and first.url.params["driveId"] == "d1"
    assert "/drive/v3/files" not in router.paths()  # no full listing


async def test_invalid_change_token_triggers_full_resync(router, make_config, collect, by_kind):
    _setup(router, [gfile("f4", "policy.pdf")], media=_media)
    router.get(r"/drive/v3/changes", (400, {"error": {"message": "Invalid Value", "code": 400}}))
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn, json.dumps({"tokens": {"drive:d1": "STALE"}})))
    assert [e.source_id for e in events["upsert"]] == ["f4"]
    assert json.loads(conn.next_cursor())["tokens"] == {"drive:d1": "100"}


async def test_failing_file_does_not_abort_and_is_retried(router, make_config, collect, by_kind):
    _setup(router, [gfile("bad", "locked.pdf"), gfile("ok", "fine.pdf")], media=_media)
    conn = _connector(make_config, router)
    events = by_kind(await collect(conn))
    assert [e.source_id for e in events["upsert"]] == ["ok"]
    state = json.loads(conn.next_cursor())
    assert state["retry"] == {"bad": 1} and state["tokens"]["drive:d1"] == "100"

    # Next sync: nothing changed in the feed, the failed file is fetched again and succeeds.
    router.routes = [r for r in router.routes if r[1].pattern not in (r"/drive/v3/files/[^/]+", r"/drive/v3/changes")]
    router.get(r"/drive/v3/changes", {"changes": [], "newStartPageToken": "101"})
    router.get(
        r"/drive/v3/files/[^/]+",
        lambda r: gfile("bad", "locked.pdf") if r.url.params.get("alt") != "media" else b"now readable",
    )
    conn2 = _connector(make_config, router)
    events2 = by_kind(await collect(conn2, conn.next_cursor()))
    assert [e.document.content for e in events2["upsert"]] == [b"now readable"]
    assert json.loads(conn2.next_cursor())["retry"] == {}


async def test_retry_of_vanished_file_emits_delete(router, make_config, collect, by_kind):
    _setup(router)
    router.get(r"/drive/v3/changes", {"changes": [], "newStartPageToken": "5"})
    router.routes = [r for r in router.routes if r[1].pattern != r"/drive/v3/files/[^/]+"]
    router.get(r"/drive/v3/files/gone", (404, {"error": "notFound"}))
    conn = _connector(make_config, router)
    cursor = json.dumps({"tokens": {"drive:d1": "T"}, "retry": {"gone": 2}})
    events = by_kind(await collect(conn, cursor))
    assert [e.source_id for e in events["delete"]] == ["gone"]


async def test_folder_scope_recursion_and_incremental_ancestry(router, make_config, collect, by_kind):
    listing = {
        "'top' in parents and trashed = false": {
            "files": [gfile("sub", "Sub", FOLDER, parents=["top"]), gfile("a", "a.pdf", parents=["top"])]
        },
        "'sub' in parents and trashed = false": {"files": [gfile("b", "b.pdf", parents=["sub"])]},
    }
    _setup(router, list=lambda r: listing[r.url.params["q"]], media=_media)
    conn = _connector(make_config, router, drive_ids=[], folder_ids=["top"])
    events = by_kind(await collect(conn))
    assert sorted(e.source_id for e in events["upsert"]) == ["a", "b"]
    assert "driveId" not in [r for r in router.calls if r.url.path == "/drive/v3/files"][0].url.params
    assert json.loads(conn.next_cursor())["tokens"] == {"folders": "100"}

    # incremental: one file under top/sub (kept), one elsewhere (dropped -> DELETE)
    router.get(r"/drive/v3/files/sub", {"id": "sub", "name": "Sub", "parents": ["top"]})
    router.get(r"/drive/v3/files/top", {"id": "top", "name": "Top", "parents": ["rootX"]})
    router.get(r"/drive/v3/files/rootX", {"id": "rootX", "name": "My Drive"})
    router.get(r"/drive/v3/files/elsewhere", {"id": "elsewhere", "name": "Other", "parents": ["rootX"]})
    router.routes = [r for r in router.routes if r[1].pattern != r"/drive/v3/files/[^/]+"] + [
        r for r in router.routes if r[1].pattern == r"/drive/v3/files/[^/]+"
    ]
    router.get(
        r"/drive/v3/changes",
        {
            "changes": [
                {"fileId": "b", "file": gfile("b", "b.pdf", parents=["sub"])},
                {"fileId": "z", "file": gfile("z", "z.pdf", parents=["elsewhere"])},
            ],
            "newStartPageToken": "101",
        },
    )
    conn2 = _connector(make_config, router, drive_ids=[], folder_ids=["top"])
    events2 = by_kind(await collect(conn2, conn.next_cursor()))
    assert [e.source_id for e in events2["upsert"]] == ["b"]
    assert [e.source_id for e in events2["delete"]] == ["z"]


async def test_export_format_overrides_and_mime_filter(router, make_config, collect):
    _setup(router, [gfile("f1", "Handbook", DOC), gfile("f2", "Budget", SHEET), gfile("f3", "x.pdf")], media=_media)
    conn = _connector(
        make_config,
        router,
        export_formats={"document": "docx", "spreadsheet": "xlsx"},
        include_mime_types=[DOC, SHEET],
    )
    events = await collect(conn)
    docs = {e.source_id: e.document for e in events}
    assert set(docs) == {"f1", "f2"}
    assert docs["f1"].filename == "Handbook.docx" and docs["f1"].mime_type.endswith("wordprocessingml.document")
    assert docs["f2"].filename == "Budget.xlsx"


async def test_permission_failure_uses_default_acl(router, make_config, collect, caplog):
    _setup(router, [gfile("f1", "a.pdf")], perms=(403, {"error": "forbidden"}), media=_media)
    with caplog.at_level("WARNING"):
        (event,) = await collect(_connector(make_config, router))
    assert event.document.acl == [] and "default_acl" in caplog.text


async def test_one_scope_failing_does_not_abort_others(router, make_config, collect, by_kind):
    _setup(router, [gfile("f1", "a.pdf")], media=_media)
    router.routes.insert(0, ("GET", __import__("re").compile(r"/drive/v3/changes/startPageToken"),
                             lambda r: (httpx.Response(404, json={}) if r.url.params.get("driveId") == "dX"
                                        else httpx.Response(200, json={"startPageToken": "100"}))))
    conn = _connector(make_config, router, drive_ids=["dX", "d1"])
    events = by_kind(await collect(conn))
    assert len(events["upsert"]) == 1
    assert list(json.loads(conn.next_cursor())["tokens"]) == ["drive:d1"]


async def test_all_scopes_failing_raises(router, make_config, collect):
    router.get(r"/drive/v3/changes/startPageToken", (403, {"error": "denied"}))
    with pytest.raises(ConnectorError, match="Google Drive sync failed"):
        await collect(_connector(make_config, router))


async def test_user_corpus_when_no_scope_configured(router, make_config, collect):
    _setup(router, [gfile("f1", "a.pdf")], media=_media)
    conn = _connector(make_config, router, drive_ids=[])
    await collect(conn)
    params = next(r for r in router.calls if r.url.path == "/drive/v3/files").url.params
    assert params["corpora"] == "user" and "driveId" not in params
    assert await conn.healthcheck() is False  # /about not mocked -> 404


class _FakeCreds:
    def __init__(self) -> None:
        self.valid = False
        self.token: str | None = None
        self.refreshes = 0

    def refresh(self, request: Any) -> None:
        self.refreshes += 1
        self.valid, self.token = True, f"t{self.refreshes}"


async def test_google_auth_refreshes_once_in_thread():
    creds = _FakeCreds()
    auth = GoogleAuth(credentials=creds)
    assert await auth.token() == "t1"
    assert await auth.token() == "t1"
    assert creds.refreshes == 1


def test_service_account_credentials_errors(make_config, tmp_path):
    with pytest.raises(ConnectorError, match="credentials_file"):
        GoogleDriveConnector(make_config("google_drive", options={"drive_ids": ["d"]}))
    bad = GoogleAuth(credentials_json="{not json")
    with pytest.raises(ConnectorError, match="Invalid Google service-account"):
        bad._build()
    missing = GoogleAuth(credentials_file=str(tmp_path / "nope.json"))
    with pytest.raises(ConnectorError, match="Invalid Google service-account"):
        missing._build()


def test_service_account_subject_is_applied(monkeypatch):
    from google.oauth2 import service_account

    seen: dict[str, Any] = {}

    class Creds:
        def with_subject(self, subject: str) -> str:
            seen["subject"] = subject
            return "delegated"

    monkeypatch.setattr(
        service_account.Credentials, "from_service_account_info", classmethod(lambda cls, info, scopes: Creds())
    )
    auth = GoogleAuth(credentials_json={"type": "service_account"}, subject="admin@corp.com")
    assert auth._build() == "delegated" and seen["subject"] == "admin@corp.com"


def test_registered():
    assert resolve("connector", "google_drive") is GoogleDriveConnector
