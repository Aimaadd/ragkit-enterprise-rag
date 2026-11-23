import httpx
import pytest

from ragkit.connectors.gitlab import GitLabConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import DocumentStatus
from ragkit.core.registry import resolve

BASE = "https://gitlab.corp"
API = "/api/v4"
PID = 42
PROJECT = f"{API}/projects/{PID}"


def sha(c: str) -> str:
    return c * 40


def node(path, c, kind="blob"):
    return {"id": sha(c), "name": path.rsplit("/", 1)[-1], "type": kind, "path": path, "mode": "100644"}


TREE_PAGE_1 = [node("README.md", "a"), node("docs", "9", "tree"), node("docs/setup.md", "b")]
TREE_PAGE_2 = [node("docs/broken.md", "c"), node("src/app.py", "d"), node("docs/faq.rst", "e")]
RAW = {sha("a"): b"# Readme\n", sha("b"): b"## Setup\nrun", sha("e"): b"FAQ\n===\n"}


def setup_project(router, *, visibility="private", head="head1", page2=TREE_PAGE_2, extra=None):
    router.add(
        PROJECT,
        {
            "id": PID, "path_with_namespace": "acme/docs", "default_branch": "main",
            "visibility": visibility, "web_url": f"{BASE}/acme/docs", "archived": False,
        },
    )  # fmt: skip
    router.add(f"{PROJECT}/repository/commits/main", {"id": head})

    def tree(request):
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=page2)
        return httpx.Response(200, json=TREE_PAGE_1, headers={"X-Next-Page": "2"})

    router.add(f"{PROJECT}/repository/tree", tree)
    for s, data in {**RAW, **(extra or {})}.items():
        router.add(f"{PROJECT}/repository/blobs/{s}/raw", content=data)


def connector(cfg, router, **opts):
    options = {"token": "glpat-x", "base_url": BASE, "projects": [PID], **opts}
    return GitLabConnector(cfg("gitlab", **options), transport=router.transport)


def test_registered():
    assert resolve("connector", "gitlab") is GitLabConnector


async def test_full_sync_files(cfg, router, collect, h):
    setup_project(router)
    events, cursor = await collect(connector(cfg, router))
    ev = h.by_id(events)

    assert router.requests[0].headers["PRIVATE-TOKEN"] == "glpat-x"
    assert h.kinds(events) == {
        "acme/docs:README.md": "upsert",
        "acme/docs:docs/setup.md": "upsert",
        "acme/docs:docs/broken.md": "seen",  # blob 404: kept, sync continues
        "acme/docs:docs/faq.rst": "upsert",
    }
    doc = ev["acme/docs:README.md"].document
    assert doc.title == "Readme" and doc.version == sha("a") and doc.mime_type == "text/markdown"
    assert doc.url == f"{BASE}/acme/docs/-/blob/main/README.md"
    assert doc.acl == ["gitlab:acme/docs"] and doc.metadata["project"] == "acme/docs"
    assert doc.metadata["env"] == "test"
    state = h.cursor_of(cursor)["projects"]["acme/docs"]
    assert state["head"] is None and "docs/broken.md" not in state["files"]
    assert len(router.calls(f"{PROJECT}/repository/tree")) == 2  # X-Next-Page followed


async def test_incremental_unchanged_blobs_are_seen(cfg, router, collect, h):
    setup_project(router)
    conn = connector(cfg, router)
    _, cursor = await collect(conn)

    setup_project(router, head="head2", extra={sha("c"): b"# fixed"})
    router.requests.clear()
    events, _ = await collect(conn, cursor)
    kinds = h.kinds(events)
    assert kinds["acme/docs:docs/broken.md"] == "upsert"
    assert kinds["acme/docs:README.md"] == "seen" and kinds["acme/docs:docs/setup.md"] == "seen"
    raw = [r.url.path for r in router.requests if r.url.path.endswith("/raw")]
    assert raw == [f"{PROJECT}/repository/blobs/{sha('c')}/raw"]


async def test_project_path_is_url_encoded_and_public_acl(cfg, router, collect):
    setup_project(router, visibility="public")
    router.add("/api/v4/projects/acme/docs", router.routes[-1][3][0])  # path-form answers the same
    default = connector(cfg, router, projects=["acme/docs"])
    events, _ = await collect(default)
    assert "acme%2Fdocs" in str(router.requests[0].url)
    assert events[0].document.acl == ["group:everyone"]
    opted, _ = await collect(connector(cfg, router, public_projects_are_public=True))
    assert opted[0].document.acl == ["public"]
    mapped, _ = await collect(connector(cfg, router, project_acl={"acme/docs": ["group:eng"]}))
    assert mapped[0].document.acl == ["group:eng"]


def issue(iid, state="opened", updated="2026-11-10T10:00:00Z", confidential=False, notes=2):
    return {
        "iid": iid, "title": f"Issue {iid}", "description": "# Context\nbroken", "state": state,
        "labels": ["bug", "p1"], "assignees": [{"name": "Bob", "username": "bob"}],
        "author": {"name": "Alice", "username": "alice"}, "milestone": {"title": "12.0"},
        "created_at": "2026-11-01T10:00:00Z", "updated_at": updated, "closed_at": None,
        "web_url": f"{BASE}/acme/docs/-/issues/{iid}", "confidential": confidential,
        "user_notes_count": notes,
    }  # fmt: skip


async def test_issues_notes_confidential_and_incremental(cfg, router, collect, h):
    setup_project(router)
    pages = {
        "1": httpx.Response(200, json=[issue(1), issue(2, confidential=True, notes=0)], headers={"X-Next-Page": "2"}),
        "2": httpx.Response(200, json=[issue(3, state="closed", updated="2026-11-15T10:00:00Z", notes=0)]),
    }
    router.add(f"{PROJECT}/issues", lambda r: pages[r.url.params.get("page", "1")])
    router.add(
        f"{PROJECT}/issues/1/notes",
        [
            {"body": "assigned to @bob", "system": True, "author": {"name": "Alice"}, "created_at": "2026-11-02T10:00:00Z"},
            {"body": "Root cause: DNS\n## Fix", "system": False, "author": {"name": "Carol"}, "created_at": "2026-11-03T10:00:00Z"},
        ],
    )  # fmt: skip
    conn = connector(cfg, router, include_issues=True, closed_issues_status="obsolete")
    events, cursor = await collect(conn)
    ev = h.by_id(events)
    issue_ids = [e.source_id for e in events if ":issue:" in e.source_id]
    assert issue_ids == ["acme/docs:issue:1", "acme/docs:issue:3"]  # confidential not indexed

    md = h.text(ev["acme/docs:issue:1"])
    assert md.startswith("# acme/docs#1 Issue 1") and "| Étiquettes | bug, p1 |" in md
    assert "### Carol — 2026-11-03" in md and "assigned to @bob" not in md and "#### Fix" in md
    assert "## Description\n\n### Context" in md
    assert ev["acme/docs:issue:3"].document.status is DocumentStatus.OBSOLETE
    assert router.param(router.calls(f"{PROJECT}/issues")[0], "order_by") == "updated_at"

    events2, _ = await collect(conn, cursor)
    assert {e.kind.value for e in events2 if ":issue:" in e.source_id} == {"seen"}

    # opt-in: confidential issues get a restricted principal, never the project ACL
    conf = connector(cfg, router, include_issues=True, include_confidential_issues=True)
    events3, _ = await collect(conf)
    d2 = h.by_id(events3)["acme/docs:issue:2"].document
    assert d2.acl == ["gitlab-confidential:acme/docs"] and d2.metadata["confidential"] is True


async def test_bearer_auth_and_fatal_error(cfg, router, collect):
    router.add(PROJECT, {"message": "401 Unauthorized"}, status=401)
    conn = connector(cfg, router, auth="bearer")
    with pytest.raises(ConnectorError, match="401"):
        await collect(conn)
    assert router.requests[0].headers["Authorization"] == "Bearer glpat-x"
    assert "PRIVATE-TOKEN" not in router.requests[0].headers


async def test_healthcheck(cfg, router):
    router.add(f"{API}/version", {"version": "17.0"})
    assert await connector(cfg, router).healthcheck() is True


def test_option_validation(cfg):
    with pytest.raises(ConnectorError, match="projects"):
        GitLabConnector(cfg("gitlab", token="t", projects=[]))
    with pytest.raises(ConnectorError, match="auth must be"):
        GitLabConnector(cfg("gitlab", token="t", projects=[1], auth="basic"))
