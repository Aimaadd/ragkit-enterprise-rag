import base64

import pytest

from ragkit.connectors.jira import JiraConnector
from ragkit.core.errors import ConnectorError
from ragkit.core.models import DocumentStatus
from ragkit.core.registry import resolve

CLOUD = "https://acme.atlassian.net"
SEARCH = "/rest/api/3/search/jql"


def adf(*paragraphs: str) -> dict:
    return {
        "type": "doc",
        "version": 1,
        "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": p}]} for p in paragraphs
        ],
    }


def issue(key, summary, updated, **fields):
    base = {
        "summary": summary,
        "status": {"name": "Done", "statusCategory": {"key": "done"}},
        "issuetype": {"name": "Incident"},
        "priority": {"name": "High"},
        "project": {"key": key.split("-")[0], "name": "Support"},
        "assignee": {"displayName": "Alice Martin"},
        "reporter": {"displayName": "Bob"},
        "labels": ["paie", "vpn"],
        "components": [{"name": "Payroll"}],
        "fixVersions": [],
        "created": "2026-11-01T08:00:00.000+0000",
        "updated": updated,
        "comment": {"total": 0, "comments": []},
    }
    return {"key": key, "fields": {**base, **fields}}


def comment(author, body, created="2026-11-02T09:00:00.000+0000", **extra):
    return {"author": {"displayName": author}, "body": body, "created": created, **extra}


ISSUES = [
    issue(
        "SUP-1",
        "VPN down for payroll",
        "2026-11-20T10:00:00.000+0000",
        description={
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "heading", "attrs": {"level": 2}, "content": [{"type": "text", "text": "Symptôme"}]},
                {
                    "type": "paragraph",
                    "content": [
                        {"type": "text", "text": "Timeout sur "},
                        {"type": "text", "text": "vpn-paie", "marks": [{"type": "strong"}]},
                    ],
                },
                {
                    "type": "bulletList",
                    "content": [
                        {
                            "type": "listItem",
                            "content": [{"type": "paragraph", "content": [{"type": "text", "text": "étape 1"}]}],
                        }
                    ],
                },
            ],
        },
        resolution={"name": "Done"},
        comment={
            "total": 3,
            "comments": [
                comment("Carol", adf("Redémarré le concentrateur.")),
                comment("Dave", adf("note interne"), visibility={"type": "role", "value": "Developers"}),
                comment("Eve", adf("Confirmé résolu."), jsdPublic=True),
            ],
        },
    ),
    issue(
        "SUP-2",
        "Doublon",
        "2026-11-20T11:00:00.000+0000",
        description=adf("Même problème que SUP-1"),
        resolution={"name": "Duplicate"},
        security={"id": "10001", "name": "Confidentiel RH"},
    ),
    issue(
        "SUP-3",
        "Broken ADF",
        "2026-11-20T09:00:00.000+0000",
        description={"type": "doc", "content": "oops"},  # converter blows up on this one
    ),
    issue("SUP-4", "Open one", "2026-11-21T12:00:00.000+0000", description=adf("En cours"), comment={"total": 0, "comments": []}),
]


def search_handler(router, issues, token_pages=2):
    """Cloud /search/jql with token pagination (2 per page)."""

    def handler(request):
        params = request.url.params
        selected = issues
        if "updated >=" in params["jql"]:
            selected = [i for i in issues if i["fields"]["updated"] >= "2026-11-21"]
        page = int(params.get("nextPageToken", "0"))
        chunk = selected[page * 2 : page * 2 + 2]
        more = (page + 1) * 2 < len(selected)
        body = {"issues": chunk, "isLast": not more}
        if more:
            body["nextPageToken"] = str(page + 1)
        if params["fields"] == "updated":
            for i in body["issues"]:
                i["fields"] = {"updated": i["fields"]["updated"]}
        return body

    router.add(SEARCH, handler)


def connector(cfg, router, **opts):
    options = {
        "base_url": CLOUD,
        "email": "bot@acme.com",
        "api_token": "tok",
        "projects": ["SUP"],
        "project_acl": {"SUP": ["group:support"]},
        "security_level_acl": {},
        **opts,
    }
    return JiraConnector(cfg("jira", **options), transport=router.transport)


def test_registered_and_resolvable():
    assert resolve("connector", "jira") is JiraConnector


async def test_full_sync_cloud(cfg, router, collect, h):
    search_handler(router, [dict(i, fields=dict(i["fields"])) for i in ISSUES])
    conn = connector(cfg, router)
    events, cursor = await collect(conn)
    ev = h.by_id(events)

    assert h.kinds(events) == {"SUP-1": "upsert", "SUP-2": "upsert", "SUP-3": "seen", "SUP-4": "upsert"}
    assert router.requests[0].headers["Authorization"] == "Basic " + base64.b64encode(b"bot@acme.com:tok").decode()
    assert router.param(router.requests[0], "jql") == 'project in ("SUP") ORDER BY updated ASC'

    doc = ev["SUP-1"].document
    md = doc.content.decode()
    assert md.startswith("# SUP-1 VPN down for payroll")
    assert "| Statut | Done |" in md and "| Assigné à | Alice Martin |" in md
    assert "## Description\n\n#### Symptôme\n\nTimeout sur **vpn-paie**\n\n- étape 1" in md
    assert "## Commentaires" in md and "### Carol — 2026-11-02" in md and "Confirmé résolu." in md
    assert "note interne" not in md  # restricted comment never leaks
    assert doc.mime_type == "text/markdown" and doc.url == f"{CLOUD}/browse/SUP-1"
    assert doc.status is DocumentStatus.ACTIVE
    assert doc.acl == ["group:support"] and doc.owner == "Alice Martin"
    assert doc.metadata["project"] == "SUP" and doc.metadata["labels"] == ["paie", "vpn"]
    assert doc.metadata["resolution"] == "Done" and doc.metadata["env"] == "test"
    assert doc.source_updated_at.isoformat().startswith("2026-11-20T10:00")

    # security level without mapping -> restricted placeholder, never the default/public ACL
    dup = ev["SUP-2"].document
    assert dup.status is DocumentStatus.OBSOLETE
    assert dup.acl == ["jira-security:10001"]

    # the broken item did not abort the sync and the cursor does not move past it
    assert h.cursor_of(cursor)["since"].startswith("2026-11-20T09:00")


async def test_security_level_mapping(cfg, router, collect, h):
    search_handler(router, [ISSUES[1]])
    conn = connector(cfg, router, security_level_acl={"Confidentiel RH": ["group:hr"]})
    events, _ = await collect(conn)
    assert events[0].document.acl == ["group:hr"]


async def test_incremental_sync_emits_seen_for_unchanged(cfg, router, collect, h):
    search_handler(router, [dict(i, fields=dict(i["fields"])) for i in ISSUES if i["key"] != "SUP-3"])
    conn = connector(cfg, router, timezone="Europe/Paris")
    cursor = '{"since":"2026-11-21T10:00:00+00:00"}'
    events, new_cursor = await collect(conn, cursor)

    assert h.kinds(events) == {"SUP-4": "upsert", "SUP-1": "seen", "SUP-2": "seen"}
    jqls = [router.param(r, "jql") for r in router.calls(SEARCH)]
    # 5 min look-back, expressed in the configured timezone (Paris = UTC+1 in November)
    assert jqls[0] == '(project in ("SUP")) AND updated >= "2026/11/21 10:55" ORDER BY updated ASC'
    assert "updated >=" not in jqls[1]
    assert router.param(router.calls(SEARCH)[1], "fields") == "updated"
    assert h.cursor_of(new_cursor)["since"].startswith("2026-11-21T12:00")


async def test_comment_pagination_and_cap(cfg, router, collect, h):
    many = [comment(f"U{i}", adf(f"msg {i}")) for i in range(6)]
    truncated = issue(
        "SUP-9", "Chatty", "2026-11-22T10:00:00.000+0000",
        description=adf("x"), comment={"total": 6, "comments": many[:1]},
    )  # fmt: skip
    search_handler(router, [truncated])
    router.add(
        "/rest/api/3/issue/SUP-9/comment",
        lambda r: {"total": 6, "comments": many[int(r.url.params["startAt"]) :]},
    )
    conn = connector(cfg, router, max_comments=2)
    events, _ = await collect(conn)
    md = h.text(events[0])
    assert "msg 5" in md and "msg 4" in md and "msg 3" not in md  # most recent N
    assert router.param(router.calls("/rest/api/3/issue/SUP-9/comment")[0], "startAt") == "4"


async def test_data_center_pat_and_wiki_text(cfg, router, collect, h):
    wiki_issue = issue(
        "DC-1", "Legacy", "2026-11-20T10:00:00.000+0000",
        description="h2. Cause\nLe {{cache}} est plein\n{code}\nflush\n{code}",
        comment={"total": 1, "comments": [comment("Zed", "Corrigé via *flush*")]},
    )  # fmt: skip

    def search(request):
        start = int(request.url.params["startAt"])
        return {"total": 2, "issues": [wiki_issue] if start == 0 else [dict(wiki_issue, key="DC-2")]}

    router.add("/rest/api/2/search", search)
    conn = JiraConnector(
        cfg("jira", base_url="https://jira.corp.local", pat="secret", projects=["DC"], page_size=1),
        transport=router.transport,
    )
    assert not conn.cloud
    events, _ = await collect(conn)
    assert [e.source_id for e in events] == ["DC-1", "DC-2"]
    assert router.requests[0].headers["Authorization"] == "Bearer secret"
    md = h.text(events[0])
    assert "### Cause" in md and "```\nflush\n```" in md and "Corrigé via *flush*" in md
    assert events[0].document.acl == ["group:everyone"]  # no project_acl -> default_acl


async def test_attachments_are_documents(cfg, router, collect, h):
    att = {
        "id": "77", "filename": "log.txt", "mimeType": "text/plain", "size": 5,
        "content": f"{CLOUD}/rest/api/3/attachment/content/77", "created": "2026-11-20T10:00:00.000+0000",
    }  # fmt: skip
    big = dict(att, id="78", filename="big.bin", size=10**9)
    with_att = issue("SUP-5", "With file", "2026-11-22T10:00:00.000+0000", description=adf("x"), attachment=[att, big])
    search_handler(router, [with_att])
    router.add("/rest/api/3/attachment/content/77", content=b"hello")
    conn = connector(cfg, router, include_attachments=True, include_comments=False)
    events, _ = await collect(conn)
    assert h.kinds(events) == {"SUP-5": "upsert", "SUP-5#attachment-77": "upsert", "SUP-5#attachment-78": "seen"}
    doc = h.by_id(events)["SUP-5#attachment-77"].document
    assert doc.content == b"hello" and doc.mime_type == "text/plain" and doc.acl == ["group:support"]
    assert doc.metadata["attachment_of"] == "SUP-5"


async def test_custom_jql_status_map_and_extra_fields(cfg, router, collect, h):
    it = issue(
        "SUP-6", "Custom", "2026-11-22T10:00:00.000+0000", description=adf("x"),
        status={"name": "Won't happen", "statusCategory": {"key": "done"}},
        customfield_10010={"value": "Prod"},
    )  # fmt: skip
    search_handler(router, [it])
    conn = connector(
        cfg, router, projects=[], jql="project = SUP AND labels = kb ORDER BY created DESC",
        fields={"customfield_10010": "Environnement"}, status_map={"won't happen": "obsolete"},
    )  # fmt: skip
    events, _ = await collect(conn)
    assert router.param(router.requests[0], "jql") == "project = SUP AND labels = kb ORDER BY updated ASC"
    assert "customfield_10010" in router.param(router.requests[0], "fields")
    assert "| Environnement | Prod |" in h.text(events[0])
    assert events[0].document.status is DocumentStatus.OBSOLETE


async def test_fatal_auth_error_raises(cfg, router, collect):
    router.add(SEARCH, {"errorMessages": ["unauthorized"]}, status=401)
    with pytest.raises(ConnectorError, match="401"):
        await collect(connector(cfg, router))


async def test_healthcheck(cfg, router):
    router.add("/rest/api/3/myself", {"accountId": "1"})
    assert await connector(cfg, router).healthcheck() is True
    router.add("/rest/api/3/myself", {}, status=401)
    assert await connector(cfg, router).healthcheck() is False


def test_option_validation(cfg):
    with pytest.raises(ConnectorError, match="projects"):
        JiraConnector(cfg("jira", base_url=CLOUD, email="a", api_token="b"))
    with pytest.raises(ConnectorError, match="pat"):
        JiraConnector(cfg("jira", base_url=CLOUD, projects=["A"]))
    with pytest.raises(ConnectorError, match="timezone"):
        JiraConnector(cfg("jira", base_url=CLOUD, pat="x", projects=["A"], timezone="Mars/Base"))
