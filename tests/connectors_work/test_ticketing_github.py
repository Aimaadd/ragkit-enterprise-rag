import json

import httpx
import pytest

from ragkit.connectors.github import GitHubConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import DocumentStatus
from ragkit.core.registry import resolve

API = "https://api.github.com"
REPO = "/repos/acme/docs"


def sha(c: str) -> str:
    return c * 40


def tree(*entries, root="t1"):
    return {"sha": root * 40 if len(root) == 1 else root, "truncated": False, "tree": list(entries)}


def blob(path, c, size=20, kind="blob", mode="100644"):
    return {"path": path, "type": kind, "sha": sha(c), "size": size, "mode": mode}


ENTRIES = [
    blob("README.md", "a"),
    blob("docs/guide.md", "b"),
    blob("docs/broken.md", "c"),
    blob("docs/huge.md", "d", size=50_000_000),
    blob("docs/howto.rst", "e"),
    blob("src/main.py", "f"),
    blob("docs", "9", kind="tree", mode="040000"),
]
CONTENT = {
    sha("a"): b"# Project\n\nIntro",
    sha("b"): b"No heading here\n\n## Setup\nrun it",
    sha("e"): b"Howto\n=====\n",
}


def setup_repo(router, entries=ENTRIES, *, private=True, visibility=None, root="t1", content=None):
    router.add(
        REPO,
        {
            "default_branch": "main",
            "private": private,
            "visibility": visibility or ("private" if private else "public"),
            "html_url": "https://github.com/acme/docs",
            "archived": False,
        },
    )
    router.add(f"{REPO}/git/trees/main", tree(*entries, root=root))
    contents = {**CONTENT, **(content or {})}
    for s, data in contents.items():
        router.add(f"{REPO}/git/blobs/{s}", content=data)
    # sha("c") has no route -> 404 -> the file fails but the sync continues


def connector(cfg, router, **opts):
    options = {"token": "ghp_x", "repos": ["acme/docs"], **opts}
    return GitHubConnector(cfg("github", **options), transport=router.transport)


def test_registered():
    assert resolve("connector", "github") is GitHubConnector


async def test_full_sync_files(cfg, router, collect, h):
    setup_repo(router)
    events, cursor = await collect(connector(cfg, router))
    ev = h.by_id(events)

    assert router.requests[0].headers["Authorization"] == "Bearer ghp_x"
    assert h.kinds(events) == {
        "acme/docs:README.md": "upsert",
        "acme/docs:docs/guide.md": "upsert",
        "acme/docs:docs/broken.md": "seen",  # fetch failed: no deletion, sync continues
        "acme/docs:docs/howto.rst": "upsert",
    }  # huge.md skipped, src/main.py not matched, tree entry ignored

    readme = ev["acme/docs:README.md"].document
    assert readme.content == CONTENT[sha("a")] and readme.mime_type == "text/markdown"
    assert readme.title == "Project" and readme.filename == "README.md"
    assert readme.version == sha("a")
    assert readme.url == "https://github.com/acme/docs/blob/main/README.md"
    assert readme.metadata["repo"] == "acme/docs" and readme.metadata["env"] == "test"
    assert readme.acl == ["github:acme/docs"]  # private repo, no mapping -> restricted principal
    assert ev["acme/docs:docs/guide.md"].document.title == "Guide"
    assert ev["acme/docs:docs/howto.rst"].document.mime_type == "text/x-rst"

    state = h.cursor_of(cursor)["repos"]["acme/docs"]
    assert state["branch"] == "main" and state["tree"] is None  # a failure keeps the tree "dirty"
    assert state["files"] == {"README.md": "a" * 12, "docs/guide.md": "b" * 12, "docs/howto.rst": "e" * 12}


async def test_incremental_seen_when_blob_sha_unchanged(cfg, router, collect, h):
    setup_repo(router)
    conn = connector(cfg, router)
    _, cursor = await collect(conn)

    # next sync: README changed, broken.md now fetchable
    changed = [blob("README.md", "1"), *ENTRIES[1:]]
    setup_repo(router, changed, root="t2", content={sha("1"): b"# Project v2", sha("c"): b"# Fixed"})
    router.requests.clear()
    events, cursor2 = await collect(conn, cursor)

    assert h.kinds(events) == {
        "acme/docs:README.md": "upsert",
        "acme/docs:docs/guide.md": "seen",
        "acme/docs:docs/broken.md": "upsert",
        "acme/docs:docs/howto.rst": "seen",
    }
    fetched = [r.url.path.rsplit("/", 1)[1] for r in router.requests if "/git/blobs/" in r.url.path]
    assert sorted(fetched) == sorted([sha("1"), sha("c")])  # unchanged blobs are not downloaded
    state = h.cursor_of(cursor2)["repos"]["acme/docs"]
    assert state["tree"] == "t2"


async def test_unchanged_tree_with_capped_cursor_emits_seen(cfg, router, collect, h):
    setup_repo(router, ENTRIES[:2] + ENTRIES[4:5])
    conn = connector(cfg, router, cursor_max_files=1)
    _, cursor = await collect(conn)
    assert h.cursor_of(cursor)["repos"]["acme/docs"]["files"] is None  # over the cap
    router.requests.clear()
    events, _ = await collect(conn, cursor)
    assert set(h.kinds(events).values()) == {"seen"}
    assert not [r for r in router.requests if "/git/blobs/" in r.url.path]


async def test_acl_modes(cfg, router, collect):
    setup_repo(router, [ENTRIES[0]], private=False)
    default, _ = await collect(connector(cfg, router))
    assert default[0].document.acl == ["group:everyone"]  # public repo is NOT implicitly public
    opted, _ = await collect(connector(cfg, router, public_repos_are_public=True))
    assert opted[0].document.acl == ["public"]
    mapped, _ = await collect(connector(cfg, router, repo_acl={"acme/docs": ["group:eng"]}))
    assert mapped[0].document.acl == ["group:eng"]


async def test_issues_with_comments_pagination_and_incremental(cfg, router, collect, h):
    setup_repo(router, [])
    open_issue = {
        "number": 1, "title": "Login fails", "state": "open", "body": "# Steps\nclick login",
        "html_url": "https://github.com/acme/docs/issues/1", "user": {"login": "alice"},
        "labels": [{"name": "bug"}], "assignees": [{"login": "bob"}], "comments": 1,
        "comments_url": f"{API}{REPO}/issues/1/comments", "created_at": "2026-11-01T10:00:00Z",
        "updated_at": "2026-11-10T10:00:00Z", "closed_at": None, "milestone": {"title": "v2"},
    }  # fmt: skip
    pr = dict(open_issue, number=2, pull_request={"url": "x"})
    closed = dict(
        open_issue, number=3, title="Old bug", state="closed", state_reason="completed",
        comments=0, updated_at="2026-11-15T10:00:00Z", closed_at="2026-11-15T10:00:00Z",
    )  # fmt: skip

    def issues(request):
        if request.url.params.get("page") == "2":
            return [closed]
        link = f'<{API}{REPO}/issues?page=2>; rel="next"'
        return httpx.Response(200, json=[open_issue, pr], headers={"Link": link})

    router.add(f"{REPO}/issues", issues)
    router.add(
        f"{REPO}/issues/1/comments",
        [{"user": {"login": "carol"}, "body": "Fixed in #9\n## detail", "created_at": "2026-11-10T09:00:00Z"}],
    )
    conn = connector(cfg, router, include_issues=True, closed_issues_status="obsolete")
    events, cursor = await collect(conn)
    ev = h.by_id(events)
    files_free = [e for e in events if ":issue:" in e.source_id]
    assert [e.source_id for e in files_free] == ["acme/docs:issue:1", "acme/docs:issue:3"]  # PR skipped

    d1 = ev["acme/docs:issue:1"].document
    md = d1.content.decode()
    assert md.startswith("# acme/docs#1 Login fails") and "| Étiquettes | bug |" in md
    assert "## Description\n\n### Steps\nclick login" in md
    assert "### carol — 2026-11-10" in md and "#### detail" in md
    assert d1.status is DocumentStatus.ACTIVE and d1.metadata["state"] == "open"
    d3 = ev["acme/docs:issue:3"].document
    assert d3.status is DocumentStatus.OBSOLETE and d3.metadata["state"] == "closed"
    assert d3.metadata["state_reason"] == "completed"
    assert h.cursor_of(cursor)["repos"]["acme/docs"]["issues_since"].startswith("2026-11-15T10:00")

    events2, _ = await collect(conn, cursor)
    assert {e.kind.value for e in events2 if ":issue:" in e.source_id} == {"seen"}


async def test_discussions_graphql_and_enterprise_url(cfg, router, collect, h):
    ghe = "https://ghe.corp/api/v3"
    router.add("/api/v3/repos/acme/docs", {"default_branch": "main", "private": True, "html_url": "https://ghe.corp/acme/docs"})
    router.add("/api/v3/repos/acme/docs/git/trees/main", tree())
    node = {
        "number": 5, "title": "How to deploy?", "body": "Anyone?", "url": "https://ghe.corp/acme/docs/discussions/5",
        "createdAt": "2026-11-01T10:00:00Z", "updatedAt": "2026-11-12T10:00:00Z", "closed": False,
        "category": {"name": "Q&A"}, "author": {"login": "dan"},
        "answer": {"body": "Use the pipeline", "author": {"login": "eve"}},
        "comments": {"nodes": [{"author": {"login": "eve"}, "body": "see docs", "createdAt": "2026-11-11T10:00:00Z"}]},
    }  # fmt: skip

    def graphql(request):
        variables = json.loads(request.content)["variables"]
        assert variables["owner"] == "acme" and variables["name"] == "docs"
        if variables["after"] is None:
            return {"data": {"repository": {"discussions": {"pageInfo": {"hasNextPage": True, "endCursor": "c1"}, "nodes": [node]}}}}
        return {"data": {"repository": {"discussions": {"pageInfo": {"hasNextPage": False}, "nodes": [dict(node, number=6, title="Second")]}}}}

    router.add("/api/graphql", graphql, method="POST")
    conn = GitHubConnector(
        cfg("github", token="t", repos=["acme/docs"], base_url=ghe, include_discussions=True),
        transport=router.transport,
    )
    events, cursor = await collect(conn)
    assert [e.source_id for e in events] == ["acme/docs:discussion:5", "acme/docs:discussion:6"]
    md = h.text(events[0])
    assert "| Catégorie | Q&A |" in md and "## Réponse acceptée\n\nUse the pipeline" in md
    assert h.cursor_of(cursor)["repos"]["acme/docs"]["discussions_since"].startswith("2026-11-12")


async def test_missing_repo_is_fatal(cfg, router, collect):
    router.add(REPO, {"message": "Not Found"}, status=404)
    with pytest.raises(ConnectorError, match="404"):
        await collect(connector(cfg, router))


async def test_healthcheck(cfg, router):
    router.add("/rate_limit", {"rate": {}})
    assert await connector(cfg, router).healthcheck() is True


def test_option_validation(cfg):
    with pytest.raises(ConnectorError, match="org/repo"):
        GitHubConnector(cfg("github", token="t", repos=["justname"]))
    with pytest.raises(ConnectorError, match="token"):
        GitHubConnector(cfg("github", repos=["a/b"]))
